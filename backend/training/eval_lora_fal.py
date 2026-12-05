"""Evaluate a FLUX 3 Image Klein hairline LoRA (trained with fal's klein trainer) on real and test photos.

Each input runs twice on fal's base edit-image/lora endpoint, with the same seed: once without the
LoRA (baseline) and once with it. Real photos are then pasted back with the app's own mask and
blend (fill zone + inpaint mask, lighting correction, pyramid blend), so nothing outside the zone
changes, and scored on zone coverage. Synthetic test pairs are scored against their real target.

Usage (from backend/):
    python -m training.eval_lora_fal LORA_URL OUT_DIR --photos a.jpg b.jpg ... [--pairs DATASET/test --n-pairs 12]

Cost: $0.035 per output image up to 1 MP, two calls per input. Key from FAL_KEY or
~/.config/hairline/fal_key, never printed.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import random
import sys
import time
from pathlib import Path

import httpx
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hairline.composite import align_to_original, lighting_correction, pyramid_blend  # noqa: E402
from hairline.face import detect_faces  # noqa: E402
from hairline.mask import fill_zone_mask, inpaint_mask  # noqa: E402
from hairline.prompts import build_prompt  # noqa: E402
from hairline.segment import category_mask, hair_probability  # noqa: E402

ENDPOINT = "blackforestlabs/flux-3/klein/base/edit-image/lora"
PRICE = 0.035  # USD per output image up to 1 MP


def key() -> str:
    return os.environ.get("FAL_KEY") or (Path.home() / ".config/hairline/fal_key").read_text().strip()


def uri(img: Image.Image) -> str:
    b = io.BytesIO()
    img.save(b, "JPEG", quality=95)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def edit(img: Image.Image, prompt: str, loras: list[dict], seed: int) -> tuple[Image.Image, float]:
    t0 = time.time()
    w, h = img.size
    s = min(1.0, (1024 * 1024 / (w * h)) ** 0.5)
    size = {"width": int(w * s) // 16 * 16, "height": int(h * s) // 16 * 16}
    r = httpx.post(f"https://fal.run/{ENDPOINT}", headers={"Authorization": f"Key {key()}"}, timeout=300,
                   json={"prompt": prompt, "image_urls": [uri(img)], "loras": loras, "seed": seed,
                         "image_size": size, "num_images": 1, "output_format": "png"})
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    url = r.json()["images"][0]["url"]
    data = base64.b64decode(url.split(",", 1)[1]) if url.startswith("data:") else httpx.get(url, timeout=120).content
    return Image.open(io.BytesIO(data)).convert("RGB").resize(img.size, Image.LANCZOS), time.time() - t0


def paste_back(orig: Image.Image, gen: Image.Image) -> tuple[Image.Image, float, float]:
    """App's composite. Returns (result, zone coverage %, max change outside the mask)."""
    face = detect_faces(orig)[0]
    cats = category_mask(orig)
    lo, hi = face.oval_x
    w, h = orig.size
    box = (int(max(0, lo - 0.45 * face.width)), int(max(0, face.forehead_y - 0.9 * face.height)),
           int(min(w, hi + 0.45 * face.width)), int(min(h, face.brow_top_y)))
    zone = fill_zone_mask(face, cats, hair_probability(orig, box), coverage=50)
    alpha = inpaint_mask(face, zone, cats)
    gf = detect_faces(gen)
    if gf:
        gen = align_to_original(gen, face, gf[0], orig.size).image
    gen = lighting_correction(orig, gen, alpha > 0.02, sigma=0.05 * face.width)
    res = pyramid_blend(orig, gen, alpha)
    o, r = np.asarray(orig).astype(int), np.asarray(res).astype(int)
    outside = float(np.abs(r[alpha == 0] - o[alpha == 0]).max()) if (alpha == 0).any() else 0.0
    cov = 100.0 * ((hair_probability(res, box) >= 0.5) & zone).sum() / max(zone.sum(), 1)
    return res, cov, outside


def sheet(rows: list[tuple[str, list[tuple[str, Image.Image]]]], path: Path, tile: int = 360) -> None:
    cols = max(len(r[1]) for r in rows)
    out = Image.new("RGB", (cols * (tile + 8), len(rows) * (tile + 40)), "white")
    d = ImageDraw.Draw(out)
    for i, (title, cells) in enumerate(rows):
        for j, (label, im) in enumerate(cells):
            s = tile / max(im.size)
            out.paste(im.resize((int(im.width * s), int(im.height * s))), (j * (tile + 8), i * (tile + 40) + 34))
            d.text((j * (tile + 8) + 4, i * (tile + 40) + 4), (title + "  " if j == 0 else "") + label, fill="black")
    out.save(path, quality=90)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lora_url")
    ap.add_argument("out", type=Path)
    ap.add_argument("--photos", nargs="*", type=Path, default=[])
    ap.add_argument("--pairs", type=Path, help="dataset split folder with control/ and target/")
    ap.add_argument("--n-pairs", type=int, default=12)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    prompt = build_prompt("hairline", 50)
    lora = [{"path": args.lora_url, "scale": args.scale}]
    spent, report = 0.0, {"photos": {}, "pairs": {}}

    for p in args.photos:
        orig = Image.open(p).convert("RGB")
        cells, rec = [("original", orig)], {}
        for tag, loras in (("baseline", []), ("lora", lora)):
            gen, secs = edit(orig, prompt, loras, args.seed)
            spent += PRICE
            res, cov, outside = paste_back(orig, gen)
            res.save(args.out / f"{p.stem}_{tag}.png")
            rec[tag] = {"coverage": round(cov, 1), "outside_max_change": outside, "seconds": round(secs, 1)}
            cells.append((f"{tag}: {cov:.0f}% filled, {secs:.0f}s", res))
            print(f"{p.stem} {tag}: coverage {cov:.0f}% outside {outside:.0f} {secs:.0f}s", flush=True)
        report["photos"][p.stem] = rec
        sheet([(p.stem, cells)], args.out / f"{p.stem}_sheet.jpg", tile=520)

    if args.pairs:
        ids = sorted(x.stem for x in (args.pairs / "control").glob("*.jpg"))
        random.Random(args.seed).shuffle(ids)
        rows = []
        for i in ids[: args.n_pairs]:
            ctrl = Image.open(args.pairs / "control" / f"{i}.jpg").convert("RGB")
            tgt = Image.open(args.pairs / "target" / f"{i}.jpg").convert("RGB")
            mask = np.asarray(Image.open(args.pairs / "mask" / f"{i}.png").convert("L").resize(ctrl.size)) > 127
            cells, rec = [("receded input", ctrl)], {}
            for tag, loras in (("baseline", []), ("lora", lora)):
                gen, secs = edit(ctrl, prompt, loras, args.seed)
                spent += PRICE
                g, t = np.asarray(gen).astype(float), np.asarray(tgt).astype(float)
                err = float(np.abs(g[mask] - t[mask]).mean()) if mask.any() else float("nan")
                rec[tag] = {"mae_in_removed_hair": round(err, 1)}
                cells.append((f"{tag}: err {err:.0f}", gen))
            cells.append(("real target", tgt))
            report["pairs"][i] = rec
            rows.append((i[:8], cells))
            print(f"pair {i}: baseline {rec['baseline']['mae_in_removed_hair']} lora {rec['lora']['mae_in_removed_hair']}", flush=True)
        sheet(rows, args.out / "test_pairs_sheet.jpg", tile=240)

    report["estimated_cost_usd"] = round(spent, 3)
    json.dump(report, open(args.out / "report.json", "w"), indent=2)
    print(f"estimated cost ${spent:.2f}")


if __name__ == "__main__":
    main()
