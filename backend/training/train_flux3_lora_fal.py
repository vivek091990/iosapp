"""Train a hairline LoRA with fal's managed FLUX 3 Image Klein edit trainer, and download it.

Input: a zip of edit pairs (ROOT_start.jpg receded "before", ROOT_end.jpg full-hairline "after",
ROOT.txt instruction), e.g. made from training.build_dataset's train split. Upload it to fal
storage first (fal_client.upload_file) and pass the URL.

Usage (from backend/, needs `pip install fal-client requests`):
    python -m training.train_flux3_lora_fal DATA_ZIP_URL OUT_DIR [--steps 1200] [--resolution 768]

Price (fal, Dec 2026): $0.002 per step x 2.11 for one input image per pair, so 1200 steps = $5.06.
The first run (512 synthetic pairs, 1200 steps, lr 1e-4, 768 px) trained in 12 minutes and produced
a rank-32 LoRA. Licence: FLUX Kommunity (commercial output only under $5M annual revenue, with
content filtering and AI disclosure). The model is about 18.5 GB at 4-bit, too big for a 16 GB Mac,
so it runs on fal: blackforestlabs/flux-3/klein/base/edit-image/lora ($0.035 per image).
Key from FAL_KEY or ~/.config/hairline/fal_key, never printed.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

ENDPOINT = "blackforestlabs/flux-3/klein/base/trainer/edit"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_url")
    ap.add_argument("out", type=Path)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--resolution", default="768", choices=["512", "768", "1024"])
    args = ap.parse_args()
    os.environ.setdefault("FAL_KEY", (Path.home() / ".config/hairline/fal_key").read_text().strip())
    import fal_client
    import requests

    args.out.mkdir(parents=True, exist_ok=True)
    print(f"estimated cost ${0.002 * args.steps * 2.11:.2f}", flush=True)
    handle = fal_client.submit(ENDPOINT, arguments={"images_data_url": args.data_url, "steps": args.steps,
                                                    "learning_rate": args.lr, "resolution": args.resolution})
    (args.out / "job.json").write_text(json.dumps({"endpoint": ENDPOINT, "request_id": handle.request_id,
                                                   "steps": args.steps, "lr": args.lr, "resolution": args.resolution}))
    t0 = time.time()
    while type(fal_client.status(ENDPOINT, handle.request_id, with_logs=False)).__name__ != "Completed":
        time.sleep(60)
    res = fal_client.result(ENDPOINT, handle.request_id)
    for k in ("lora_file", "config_file"):
        f = res[k]
        (args.out / f["file_name"]).write_bytes(requests.get(f["url"], timeout=600).content)
    (args.out / "lora_url.txt").write_text(res["lora_file"]["url"])
    print(f"done in {(time.time() - t0) / 60:.0f} min; LoRA URL in {args.out / 'lora_url.txt'}")


if __name__ == "__main__":
    main()
