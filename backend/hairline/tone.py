"""Pull the new hair's color toward the person's existing hair.

Edit models sometimes return hair a shade lighter, warmer or greyer than the real hair, which
is the giveaway in a before/after. We shift the edited hair pixels' mean color in Lab space
toward the original hair's mean, only inside the edit mask.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from .segment import HAIR

MIN_HAIR_PIXELS = 400
STRENGTH = 0.8  # how far to move toward the original mean (1 = all the way)
MAX_SHIFT = 40.0  # Lab units; caps the correction if segmentation picked the wrong pixels


def match_hair_tone(original: Image.Image, edited: Image.Image, orig_cats: np.ndarray | None,
                    edited_cats: np.ndarray | None, mask: Image.Image) -> tuple[Image.Image, float]:
    """Return (adjusted edited image, size of the Lab shift applied)."""
    if orig_cats is None or edited_cats is None:
        return edited, 0.0
    m = np.asarray(mask, dtype=np.float32) / 255.0
    orig_hair = orig_cats == HAIR
    new_hair = (edited_cats == HAIR) & (m > 0.05)
    if orig_hair.sum() < MIN_HAIR_PIXELS or new_hair.sum() < MIN_HAIR_PIXELS:
        return edited, 0.0

    orig_lab = cv2.cvtColor(np.asarray(original.convert("RGB")), cv2.COLOR_RGB2LAB).astype(np.float32)
    edit_lab = cv2.cvtColor(np.asarray(edited.convert("RGB")), cv2.COLOR_RGB2LAB).astype(np.float32)
    shift = orig_lab[orig_hair].mean(axis=0) - edit_lab[new_hair].mean(axis=0)
    size = float(np.linalg.norm(shift))
    if size > MAX_SHIFT:
        shift *= MAX_SHIFT / size
    weight = cv2.GaussianBlur(new_hair.astype(np.float32) * m * STRENGTH, (0, 0), 2)[..., None]
    out = np.clip(edit_lab + weight * shift, 0, 255).astype(np.uint8)
    return Image.fromarray(cv2.cvtColor(out, cv2.COLOR_LAB2RGB)), min(size, MAX_SHIFT)


ZONE_MIN_PIXELS = 50


def match_zone_to_hairline(original: Image.Image, edited: Image.Image, zone: np.ndarray, hair_prob: np.ndarray,
                           band_px: int, strength: float = STRENGTH) -> tuple[Image.Image, float]:
    """Match the new hair in the fill zone to the person's hair just behind the hairline.

    The reference is the original's confident hair (hair_prob >= 0.7) in a band of `band_px`
    above the zone, not the whole head: crown highlights and grey temples would skew a global
    mean. New hair is the edited image's dark, non-skin pixels inside the zone. Both the Lab mean
    and the per-channel spread are matched (Reinhard), weighted by a feathered zone mask, so
    nothing outside the zone moves. Returns (image, size of the mean shift in Lab units).
    """
    zone = zone.astype(bool)
    k = np.ones((max(1, band_px) + 1, 1), np.uint8)
    band = (cv2.dilate(zone.astype(np.uint8), k, anchor=(0, 0)) > 0) & ~zone  # grows the zone upward only
    ref = band & (hair_prob >= 0.7)
    orig_lab = cv2.cvtColor(np.asarray(original.convert("RGB")), cv2.COLOR_RGB2LAB).astype(np.float32)
    edit_lab = cv2.cvtColor(np.asarray(edited.convert("RGB")), cv2.COLOR_RGB2LAB).astype(np.float32)
    if ref.sum() < ZONE_MIN_PIXELS or zone.sum() < ZONE_MIN_PIXELS:
        return edited, 0.0
    ref_px = orig_lab[ref]
    # New hair = darker half of the zone in the edit (skin between strands stays as it is).
    zl = edit_lab[..., 0]
    new_hair = zone & (zl <= np.median(zl[zone]))
    if new_hair.sum() < ZONE_MIN_PIXELS:
        return edited, 0.0
    src = edit_lab[new_hair]
    mu_s, sd_s = src.mean(0), src.std(0) + 1e-3
    mu_r, sd_r = ref_px.mean(0), ref_px.std(0) + 1e-3
    shift = mu_r - mu_s
    size = float(np.linalg.norm(shift))
    scale = MAX_SHIFT / size if size > MAX_SHIFT else 1.0
    matched = (edit_lab - mu_s) * np.clip(sd_r / sd_s, 0.6, 1.6) + mu_s + shift * scale
    # Weight: strongest on new hair, lighter on the rest of the zone, feathered at the edge.
    w = cv2.GaussianBlur((new_hair * 1.0 + (zone & ~new_hair) * 0.5).astype(np.float32), (0, 0), 2)
    w = (np.clip(w, 0, 1) * strength * cv2.GaussianBlur(zone.astype(np.float32), (0, 0), 2))[..., None]
    out = np.clip(edit_lab * (1 - w) + matched * w, 0, 255).astype(np.uint8)
    return Image.fromarray(cv2.cvtColor(out, cv2.COLOR_LAB2RGB)), min(size, MAX_SHIFT)
