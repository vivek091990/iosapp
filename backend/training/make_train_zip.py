"""Pack training pairs into the zip fal's edit trainers read, and optionally upload it.

Each pair from training.build_dataset (control/<id>.jpg = receded before, target/<id>.jpg = real
after, target/<id>.txt = instruction) becomes <prefix><id>_start.jpg, <prefix><id>_end.jpg and
<prefix><id>.txt, resized to --size. A dataset can be repeated so a small set of real people
carries more weight than a large synthetic one.

Usage (from backend/):
    python -m training.make_train_zip out/train.zip out/pairs/train [out/friends/train:4 ...] [--upload]

DATASET:N repeats that dataset N times. With --upload the zip goes to fal storage (key from
FAL_KEY or ~/.config/hairline/fal_key) and the URL is printed and saved next to the zip.
"""
from __future__ import annotations

import argparse
import io
import os
import zipfile
from pathlib import Path

from PIL import Image


def jpeg(path: Path, size: int) -> bytes:
    buf = io.BytesIO()
    Image.open(path).convert("RGB").resize((size, size), Image.LANCZOS).save(buf, "JPEG", quality=90)
    return buf.getvalue()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zip", type=Path)
    ap.add_argument("datasets", nargs="+", help="train split folders with control/ and target/, optionally :N to repeat")
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--max-pairs", type=int, default=1000, help="fal's trainers accept at most 1000 pairs; the first dataset is thinned to fit")
    args = ap.parse_args()

    args.zip.parent.mkdir(parents=True, exist_ok=True)
    specs = []
    for spec in args.datasets:
        folder, _, rep = spec.partition(":")
        folder = Path(folder).expanduser()
        controls = sorted((folder / "control").glob("*.jpg"))
        if not controls:
            raise SystemExit(f"no control/*.jpg in {folder}")
        specs.append([folder, int(rep or 1), controls])
    over = sum(len(c) * r for _, r, c in specs) - args.max_pairs
    if over > 0:  # thin the first (usually synthetic) dataset evenly
        f, r, c = specs[0]
        keep = max(1, len(c) - -(-over // r))
        specs[0][2] = [c[round(i * len(c) / keep)] for i in range(keep)]
        print(f"thinned {f} to {keep} pairs to stay within {args.max_pairs}")
    total = 0
    with zipfile.ZipFile(args.zip, "w", zipfile.ZIP_STORED) as z:
        for k, (folder, repeat, controls) in enumerate(specs):
            for r in range(repeat):
                for c in controls:
                    t, cap = folder / "target" / c.name, folder / "target" / f"{c.stem}.txt"
                    if not t.exists() or not cap.exists():
                        continue
                    root = f"d{k}r{r}_{c.stem}"
                    z.writestr(f"{root}_start.jpg", jpeg(c, args.size))
                    z.writestr(f"{root}_end.jpg", jpeg(t, args.size))
                    z.writestr(f"{root}.txt", cap.read_text())
                    total += 1
            print(f"{folder}: {len(controls)} pairs x{repeat}")
    print(f"{total} pairs -> {args.zip} ({args.zip.stat().st_size / 1e6:.0f} MB)")

    if args.upload:
        os.environ.setdefault("FAL_KEY", (Path.home() / ".config/hairline/fal_key").read_text().strip())
        import fal_client

        url = fal_client.upload_file(str(args.zip))
        args.zip.with_suffix(".url.txt").write_text(url)
        print(f"uploaded: {url}")


if __name__ == "__main__":
    main()
