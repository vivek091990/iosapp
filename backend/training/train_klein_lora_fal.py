"""Train a hairline-restoration LoRA for FLUX.2 klein base 4B (Apache 2.0) with ostris/ai-toolkit,
on a fal.ai serverless GPU that exists only for this run.

Input is the edit-pair zip that fal's trainers read (ROOT_start.jpg = receded "before",
ROOT_end.jpg = full-hairline "after", ROOT.txt = instruction), already uploaded to fal storage.
On the GPU the zip is laid out as ai-toolkit's control/target folders and trained; the LoRA
checkpoints come back to this machine. The machine stops when the call returns (keep_alive=0)
and a hard timeout caps the GPU time, and with it the cost.

Usage (from backend/, needs `pip install fal`; key from FAL_KEY or ~/.config/hairline/fal_key):
    python -m training.train_klein_lora_fal DATA_ZIP_URL OUT_DIR [--steps 1200] [--rank 16]

Cost: H100 at $4.50/h list, billed per second; about 45-75 min including install, so about
$3.50-5.60. --max-minutes (default 110) bounds the worst case at about $8.25.
The trained LoRA runs on the Mac with mflux: `--lora OUT_DIR/<file>.safetensors` on klein 4B.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import fal

MACHINE = "GPU-H100"
PRICE_PER_HOUR = 4.50  # USD list price, https://fal.ai/serverless.md
AI_TOOLKIT = "https://github.com/ostris/ai-toolkit.git"

CONFIG = """
job: extension
config:
  name: "hairline_klein4b"
  process:
    - type: "diffusion_trainer"
      training_folder: "/data/output"
      device: cuda:0
      network:
        type: "lora"
        linear: {rank}
        linear_alpha: {rank}
      save:
        dtype: float16
        save_every: {save_every}
        max_step_saves_to_keep: 6
      datasets:
        - folder_path: "/data/ds/target"
          control_path: ["/data/ds/control"]
          caption_ext: "txt"
          caption_dropout_rate: 0.05
          resolution: [512, 768]
      train:
        batch_size: 1
        steps: {steps}
        gradient_accumulation: 1
        train_unet: true
        train_text_encoder: false
        gradient_checkpointing: true
        noise_scheduler: "flowmatch"
        timestep_type: "weighted"
        optimizer: "adamw8bit"
        lr: {lr}
        dtype: bf16
        cache_text_embeddings: true
        disable_sampling: true
      model:
        name_or_path: "black-forest-labs/FLUX.2-klein-base-4B"
        arch: "flux2_klein_4b"
        quantize: false
        quantize_te: false
        low_vram: false
meta:
  name: "hairline_klein4b"
  version: "1.0"
"""


def make_remote(max_minutes: int):
    @fal.function(
        machine_type=MACHINE,
        keep_alive=0,
        max_concurrency=1,
        request_timeout=max_minutes * 60,
        requirements=["torch==2.7.1", "torchvision==0.22.1", "requests", "huggingface_hub>=0.30"],
    )
    def train_remote(data_url: str, steps: int, rank: int, lr: float, save_every: int) -> dict:
        import glob
        import shutil
        import subprocess
        import zipfile

        import requests
        from fal.toolkit import File

        t0 = time.time()
        log = []

        def sh(cmd, cwd=None):
            r = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True)
            log.append(f"$ {cmd}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
            if r.returncode != 0:
                raise RuntimeError(f"failed: {cmd}\n{r.stderr[-4000:]}")

        os.makedirs("/data/ds/control", exist_ok=True)
        os.makedirs("/data/ds/target", exist_ok=True)
        zpath = "/data/train.zip"
        with requests.get(data_url, stream=True, timeout=600) as r:
            r.raise_for_status()
            with open(zpath, "wb") as f:
                shutil.copyfileobj(r.raw, f)
        n = 0
        with zipfile.ZipFile(zpath) as z:
            for name in z.namelist():
                stem, ext = os.path.splitext(os.path.basename(name))
                if stem.endswith("_start"):
                    dst = f"/data/ds/control/{stem[:-6]}{ext}"
                elif stem.endswith("_end"):
                    dst = f"/data/ds/target/{stem[:-4]}{ext}"
                    n += 1
                elif ext == ".txt":
                    dst = f"/data/ds/target/{stem}.txt"
                else:
                    continue
                with z.open(name) as src, open(dst, "wb") as out:
                    shutil.copyfileobj(src, out)
        log.append(f"dataset: {n} pairs")

        if not os.path.exists("/data/ai-toolkit"):
            sh(f"git clone --depth 1 {AI_TOOLKIT} /data/ai-toolkit")
            sh("git submodule update --init --recursive", cwd="/data/ai-toolkit")
        sh("pip install -q -r requirements.txt", cwd="/data/ai-toolkit")
        with open("/data/config.yaml", "w") as f:
            f.write(CONFIG.format(rank=rank, steps=steps, lr=lr, save_every=save_every))
        t_train = time.time()
        sh("python run.py /data/config.yaml", cwd="/data/ai-toolkit")
        out = {"pairs": n, "setup_s": round(t_train - t0), "train_s": round(time.time() - t_train), "files": {},
               "log_tail": "\n".join(log)[-6000:]}
        for p in sorted(glob.glob("/data/output/hairline_klein4b/*.safetensors")):
            out["files"][os.path.basename(p)] = File.from_path(p)
        return out

    return train_remote


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_url")
    ap.add_argument("out", type=Path)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--max-minutes", type=int, default=110)
    args = ap.parse_args()
    if "FAL_KEY" not in os.environ:
        os.environ["FAL_KEY"] = (Path.home() / ".config/hairline/fal_key").read_text().strip()
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"GPU {MACHINE} at ${PRICE_PER_HOUR}/h, cap {args.max_minutes} min "
          f"(worst case ${PRICE_PER_HOUR * args.max_minutes / 60:.2f})", flush=True)
    t0 = time.time()
    res = make_remote(args.max_minutes)(args.data_url, args.steps, args.rank, args.lr, args.save_every)
    mins = (time.time() - t0) / 60
    import requests

    for name, f in res["files"].items():
        url = f.url if hasattr(f, "url") else f["url"]
        (args.out / name).write_bytes(requests.get(url, timeout=600).content)
    (args.out / "train_log.txt").write_text(res["log_tail"])
    print(f"done in {mins:.1f} min (setup {res['setup_s']}s, train {res['train_s']}s), {res['pairs']} pairs, "
          f"~${PRICE_PER_HOUR * mins / 60:.2f}; saved {sorted(res['files'])}")


if __name__ == "__main__":
    main()
