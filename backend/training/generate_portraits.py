"""Generate synthetic portraits of made-up adult men with full, natural hairlines.

These are the "after" images for training pairs (training.build_dataset recedes them to make
the "before"), used to try the LoRA approach before real consented photos are available. No real
people: every face is invented by FLUX.2 klein 4B (Apache 2.0), text-to-image on fal.ai.

Usage (from backend/):
    python -m training.generate_portraits ~/Documents/hairline-training/synthetic --count 20
    python -m training.generate_portraits ~/Documents/hairline-training/synthetic --count 300 --budget 4

Writes OUT/person_sNNN/portrait.png (one person per folder, the layout build_dataset reads) and
OUT/prompts.jsonl (id, seed, prompt, cost). Reruns skip people already generated, so --count can
grow in steps. The fal key is read from FAL_KEY or ~/.config/hairline/fal_key and never printed.
Stops before a request would push the estimated spend past --budget (USD).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from PIL import Image

ENDPOINT = "fal-ai/flux-2/klein/4b"
PRICE_PER_MP = 0.005  # USD, from https://fal.ai/models/fal-ai/flux-2/klein/4b/llms.txt
SIZE = {"width": 1024, "height": 1024}

AGES = ["in his late forties", "in his early fifties", "in his late thirties", "in his early twenties", "in his mid twenties", "in his late twenties", "in his early thirties",
        "in his mid thirties", "in his late thirties", "in his early forties", "in his mid forties",
        "in his early fifties", "in his mid fifties"]
ORIGINS = ["South Asian", "East Asian", "Southeast Asian", "Middle Eastern", "North African", "West African",
           "East African", "Afro-Caribbean", "Northern European", "Southern European", "Eastern European",
           "Latino", "Indigenous Latin American", "Pacific Islander", "mixed-race"]
HAIR = [
    "short tight curly {c} hair", "medium-length curly {c} hair", "short coily {c} hair with a defined hairline",
    "short twists of {c} hair", "close-cropped {c} hair with a sharp lineup",
    "short straight {c} hair", "medium-length straight {c} hair combed back", "short wavy {c} hair",
    "medium-length wavy {c} hair swept back", "short curly {c} hair", "medium-length loose curly {c} hair",
    "tight curly {c} hair", "short coily {c} hair", "short textured {c} hair pushed up", "thick {c} hair with a side part",
]
COLOURS = ["black", "dark brown", "brown", "light brown", "dark blond", "black with a few grey strands",
           "salt-and-pepper", "auburn"]
LIGHT = ["harsh midday sun with strong shadows", "dim restaurant lighting", "backlit by a window", "cool blue evening light","soft window light", "overhead indoor lighting", "warm lamp light in the evening", "bright overcast daylight outdoors",
         "late-afternoon sun outdoors", "phone camera flash", "office fluorescent lighting", "shade on a sunny street"]
SETTING = ["at home in a living room", "in a kitchen", "in an office", "in a car", "in a cafe", "on a city street",
           "in a park", "in a bedroom", "at a gym", "in a hallway"]
FRAMING = ["a front-facing phone selfie", "a front-facing portrait photo taken by a friend",
           "a casual front-facing phone photo"]
SKIN = ["deep brown skin", "dark brown skin", "brown skin", "very dark skin", "very fair skin", "fair skin", "light olive skin", "olive skin", "light brown skin", "medium brown skin",
        "brown skin", "dark brown skin", "deep brown skin", "very dark skin"]
CLOTHES = ["a plain t-shirt", "a button-up shirt", "a hoodie", "a polo shirt", "a sweater", "a denim jacket",
           "a work shirt and tie", "a sports top", "a flannel shirt", "a linen shirt"]
BEARD = ["clean-shaven", "with light stubble", "with a short beard", "with a full beard", "with a moustache"]


def build_prompt(rng: random.Random) -> str:
    hair = rng.choice(HAIR).format(c=rng.choice(COLOURS))
    return (
        f"{rng.choice(FRAMING)} of one {rng.choice(ORIGINS)} man {rng.choice(AGES)} with {rng.choice(SKIN)}, "
        f"{rng.choice(BEARD)}, wearing {rng.choice(CLOTHES)}, "
        f"with {hair} and a full, natural hairline with no recession at the temples. "
        f"His whole forehead and hairline are clearly visible: no fringe over the forehead, no hat, no sunglasses. "
        f"Head and shoulders, looking at the camera, neutral or slight smile, {rng.choice(LIGHT)}, {rng.choice(SETTING)}. "
        f"Unretouched realistic smartphone photo, natural skin texture, sharp focus on the face."
    )


def fal_key() -> str:
    key = os.environ.get("FAL_KEY") or (Path.home() / ".config/hairline/fal_key").read_text().strip()
    if not key:
        raise SystemExit("No fal key: set FAL_KEY or write it to ~/.config/hairline/fal_key")
    return key


def generate(key: str, prompt: str, seed: int) -> Image.Image:
    r = httpx.post(
        f"https://fal.run/{ENDPOINT}",
        headers={"Authorization": f"Key {key}"},
        json={"prompt": prompt, "seed": seed, "image_size": SIZE, "num_images": 1, "num_inference_steps": 4,
              "output_format": "png", "enable_safety_checker": True},
        timeout=180,
    )
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
    url = r.json()["images"][0]["url"]
    return Image.open(io.BytesIO(httpx.get(url, timeout=120).content)).convert("RGB")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--count", type=int, default=20, help="total people wanted in OUT (existing ones count)")
    ap.add_argument("--budget", type=float, default=4.0, help="stop before estimated total spend passes this (USD)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=2026, help="seed for the prompt sampler")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    log = args.out / "prompts.jsonl"
    done = {json.loads(line)["id"]: json.loads(line) for line in log.read_text().splitlines()} if log.exists() else {}
    spent = sum(d.get("cost_usd", 0) for d in done.values())
    cost_each = PRICE_PER_MP * SIZE["width"] * SIZE["height"] / 1e6
    rng = random.Random(args.seed)
    jobs = []
    for i in range(1, args.count + 1):
        pid = f"person_s{i:03d}"
        prompt, seed = build_prompt(rng), rng.randrange(1, 2**31)  # drawn even when skipped: stable per id
        if pid not in done:
            jobs.append((pid, prompt, seed))
    affordable = max(0, int((args.budget - spent) // cost_each))
    if len(jobs) > affordable:
        print(f"budget: ${spent:.2f} spent, room for {affordable} more of {len(jobs)} requested")
        jobs = jobs[:affordable]
    key = fal_key()

    def run(job):
        pid, prompt, seed = job
        t0 = time.time()
        try:
            img = generate(key, prompt, seed)
        except Exception as exc:  # noqa: BLE001
            return pid, None, str(exc)
        d = args.out / pid
        d.mkdir(exist_ok=True)
        img.save(d / "portrait.png")
        return pid, {"id": pid, "seed": seed, "prompt": prompt, "cost_usd": round(cost_each, 5),
                     "seconds": round(time.time() - t0, 1), "endpoint": ENDPOINT}, None

    ok = failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool, log.open("a") as fh:
        for pid, rec, err in pool.map(run, jobs):
            if rec:
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                ok += 1
                spent += rec["cost_usd"]
            else:
                failed += 1
                print(f"{pid}: failed: {err}")
    print(f"generated {ok}, failed {failed}, total people {len(done) + ok}, estimated spend ${spent:.2f}")


if __name__ == "__main__":
    main()
