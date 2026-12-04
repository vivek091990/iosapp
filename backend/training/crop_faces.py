"""Crop every usable head out of group photos, for consent review before any training.

Usage (from backend/):
    python -m training.crop_faces ~/Documents/hairline-training/group-photos \
        ~/Documents/hairline-training/group-crops [--min-face 300]

Finds every face (the photo is also scanned in overlapping tiles, because the landmarker misses
small faces in wide shots), crops each head square with room for the hair, and keeps only crops
that can become training targets:
  - face at least --min-face px wide in the original photo
  - sharp (variance of the Laplacian over the face)
  - roughly frontal, and the same headroom/brightness checks the app uses
  - a real hairline: enough hair above the forehead (as build_dataset requires), no fringe
    covering the forehead, nothing (hat, sunglasses) over the head or eyes

Writes OUT/face_001.jpg ... for kept crops, OUT/crops.csv (every face: source, box, kept or
skipped and why) and OUT/sheet.jpg, a numbered contact sheet. Nothing is uploaded. Faces must
only be used for training after the person in them has agreed.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hairline.face import MODEL_PATH, MODEL_URL, Face, download_model  # noqa: E402
from hairline.prepare import load_photo  # noqa: E402
from hairline.quality import photo_problem  # noqa: E402
from hairline.segment import FACE_SKIN, HAIR, category_mask  # noqa: E402
from training.build_dataset import MIN_HAIR_FRACTION, crop_square, hair_coverage, head_crop_box  # noqa: E402

PHOTO_EXT = {".jpg", ".jpeg", ".png", ".heic", ".webp"}
ACCESSORY = 5  # MediaPipe multiclass "others (accessories)": hats, glasses
MIN_SHARPNESS = 40.0  # variance of the Laplacian on the face, resized to 256 px wide
MAX_FRINGE = 0.35  # share of the forehead band that is hair
MAX_ACCESSORY = 0.25  # share of the eye band or head dome that is accessories
CROP_SIZE = 1024

_detector = None


def detector():
    global _detector
    if _detector is None:
        from mediapipe.tasks.python import BaseOptions, vision

        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(download_model(MODEL_URL, MODEL_PATH))), num_faces=30
        )
        _detector = vision.FaceLandmarker.create_from_options(opts)
    return _detector


def detect(img: Image.Image) -> list[Face]:
    import mediapipe as mp

    rgb = np.ascontiguousarray(np.asarray(img.convert("RGB")))
    w, h = img.size
    res = detector().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    return [Face(np.array([[p.x * w, p.y * h] for p in lms], np.float32)) for lms in res.face_landmarks]


def find_faces(img: Image.Image) -> list[Face]:
    """Whole photo plus a 3x3 grid of overlapping tiles; duplicates merged by face centre."""
    w, h = img.size
    found: list[Face] = []
    windows = [(0, 0, w, h)]
    tw, th = int(w / 2), int(h / 2)
    for i in range(3):
        for j in range(3):
            x0, y0 = int(i * (w - tw) / 2), int(j * (h - th) / 2)
            windows.append((x0, y0, x0 + tw, y0 + th))
    for x0, y0, x1, y1 in windows:
        for f in detect(img.crop((x0, y0, x1, y1))):
            f = Face(f.points + np.array([x0, y0], np.float32))
            c = f.points.mean(0)
            dup = any(np.linalg.norm(c - g.points.mean(0)) < 0.5 * max(g.width, 1) for g in found)
            if not dup:
                found.append(f)
    return found


def check(crop: Image.Image) -> tuple[str | None, Face | None]:
    faces = detect(crop)
    if len(faces) != 1:
        return f"{len(faces)} faces in the head crop", None
    face = faces[0]
    problem = photo_problem(crop, face)
    if problem:
        return problem, face
    lo, hi = face.oval_x
    gray = np.asarray(crop.convert("L").crop((int(lo), int(face.forehead_y), int(hi), int(face.chin_y))))
    if gray.size:
        g = cv2.resize(gray, (256, max(1, int(256 * gray.shape[0] / max(gray.shape[1], 1)))))
        sharp = float(cv2.Laplacian(g, cv2.CV_64F).var())
        if sharp < MIN_SHARPNESS:
            return f"blurry (sharpness {sharp:.0f})", face
    cats = category_mask(crop)
    cover = hair_coverage(cats, face)
    if cover < MIN_HAIR_FRACTION:
        return f"not enough hair above the forehead ({cover:.2f}): hat, bald or cut off", face
    x0, x1 = int(lo + 0.2 * face.width), int(hi - 0.2 * face.width)
    band = cats[int(face.brow_top_y - 0.35 * (face.brow_top_y - face.forehead_y)):int(face.brow_top_y), x0:x1]
    if band.size and float((band == HAIR).mean()) > MAX_FRINGE:
        return "fringe over the forehead", face
    eyes = cats[int(face.brow_top_y):int(face.brow_top_y + 0.2 * face.height), int(lo):int(hi)]
    if eyes.size and float((eyes == ACCESSORY).mean()) > MAX_ACCESSORY:
        return "glasses or sunglasses", face
    dome = cats[max(0, int(face.forehead_y - 0.6 * face.height)):int(face.forehead_y), int(lo):int(hi)]
    if dome.size and float((dome == ACCESSORY).mean()) > MAX_ACCESSORY:
        return "hat or something on the head", face
    return None, face


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--min-face", type=int, default=300, help="minimum face width in the original photo (px)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows, kept = [], []
    for path in sorted(p for p in args.src.iterdir() if p.suffix.lower() in PHOTO_EXT):
        try:
            img = load_photo(path.read_bytes(), max_pixels=50_000_000)
        except Exception as exc:  # noqa: BLE001
            print(f"{path.name}: unreadable ({type(exc).__name__})")
            rows.append({"source": path.name, "face_in_photo": "", "box": "", "face_width_px": "", "kept": "",
                         "file": "", "reason": f"unreadable image ({type(exc).__name__})"})
            continue
        faces = find_faces(img)
        print(f"{path.name}: {len(faces)} faces")
        for k, f in enumerate(faces):
            box = head_crop_box(img, f)
            row = {"source": path.name, "face_in_photo": k + 1, "box": " ".join(map(str, box)),
                   "face_width_px": int(f.width), "kept": "", "file": "", "reason": ""}
            if f.width < args.min_face:
                row["reason"] = f"too small ({int(f.width)} px wide)"
            else:
                crop = crop_square(img, box, CROP_SIZE)
                reason, _ = check(crop)
                if reason:
                    row["reason"] = reason
                else:
                    name = f"face_{len(kept) + 1:03d}.jpg"
                    crop.save(args.out / name, quality=95)
                    kept.append((name, crop))
                    row.update(kept="yes", file=name)
            rows.append(row)

    with open(args.out / "crops.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["source"])
        w.writeheader()
        w.writerows(rows)

    if kept:
        cols, tile = 6, 220
        sheet = Image.new("RGB", (cols * tile, ((len(kept) + cols - 1) // cols) * (tile + 26)), "white")
        draw = ImageDraw.Draw(sheet)
        for i, (name, crop) in enumerate(kept):
            x, y = (i % cols) * tile, (i // cols) * (tile + 26)
            sheet.paste(crop.resize((tile - 8, tile - 8)), (x + 4, y + 22))
            draw.text((x + 6, y + 4), f"#{i + 1}", fill="black")
        sheet.save(args.out / "sheet.jpg", quality=90)
    skipped = len(rows) - len(kept)
    print(f"{len(rows)} faces found, {len(kept)} kept, {skipped} skipped. See {args.out / 'crops.csv'}")


if __name__ == "__main__":
    main()
