"""
FasalRakshak Pro — Vision Module
--------------------------------
HSV-space segmentation + statistical texture features from produce photos.
Extracted features feed the ML shelf-life engine (model.py).

Pipeline:
  1. Load & downscale image (max 512px) for speed
  2. Convert RGB -> HSV (vectorised, numpy)
  3. Segment damage-indicative regions with HSV masks:
       - rot_ratio     : very dark regions (black rot / soft rot patches)
       - brown_ratio   : brown hues (bruising, enzymatic browning)
       - green_ratio   : green tint (potato solanine greening / unripe)
       - mold_ratio    : desaturated bright patches (fungal bloom)
  4. Texture features:
       - v_std         : brightness variance (mottled surface = decay)
       - edge_density  : gradient-based roughness proxy (wrinkling/shrivel)
"""

from PIL import Image
import numpy as np
import io


def _rgb_to_hsv(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised RGB->HSV. arr: float32 in [0,1], shape (H,W,3). Returns H(deg), S, V."""
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    maxc = arr.max(axis=-1)
    minc = arr.min(axis=-1)
    v = maxc
    delta = maxc - minc
    s = np.where(maxc > 0, delta / np.maximum(maxc, 1e-8), 0)

    # hue
    h = np.zeros_like(maxc)
    mask = delta > 1e-8
    rc = np.where(mask, (maxc - r) / np.maximum(delta, 1e-8), 0)
    gc = np.where(mask, (maxc - g) / np.maximum(delta, 1e-8), 0)
    bc = np.where(mask, (maxc - b) / np.maximum(delta, 1e-8), 0)
    h = np.where((maxc == r) & mask, bc - gc, h)
    h = np.where((maxc == g) & mask, 2.0 + rc - bc, h)
    h = np.where((maxc == b) & mask, 4.0 + gc - rc, h)
    h = (h / 6.0) % 1.0
    return h * 360.0, s, v


def extract_features(image_bytes: bytes) -> dict:
    """Extract damage & texture features from raw image bytes."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img.thumbnail((512, 512))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    h, s, v = _rgb_to_hsv(arr)

    n = arr.shape[0] * arr.shape[1]

    # --- HSV segmentation masks -------------------------------------------
    rot_mask = v < 0.18                                    # near-black rot patches
    brown_mask = (
        ((h >= 10) & (h <= 45)) & (s > 0.25) & (v > 0.15) & (v < 0.55)
    )                                                       # bruising / browning
    green_mask = ((h >= 70) & (h <= 165)) & (s > 0.22) & (v > 0.2)  # greening
    mold_mask = (s < 0.12) & (v > 0.78)                    # pale fungal bloom

    rot_ratio = float(rot_mask.sum()) / n
    brown_ratio = float(brown_mask.sum()) / n
    green_ratio = float(green_mask.sum()) / n
    mold_ratio = float(mold_mask.sum()) / n

    # --- texture features --------------------------------------------------
    v_std = float(v.std())                                 # mottling
    gy, gx = np.gradient(v)
    edge_density = float(np.sqrt(gx**2 + gy**2).mean())    # wrinkling proxy

    return {
        "rot_ratio": round(rot_ratio, 4),
        "brown_ratio": round(brown_ratio, 4),
        "green_ratio": round(green_ratio, 4),
        "mold_ratio": round(mold_ratio, 4),
        "v_std": round(v_std, 4),
        "edge_density": round(edge_density, 4),
    }


def damage_score(features: dict, commodity: str) -> float:
    """Aggregate visual features into a single 0-1 damage score (commodity-aware)."""
    f = features
    score = (
        f["rot_ratio"] * 2.2
        + f["brown_ratio"] * 1.2
        + f["mold_ratio"] * 0.9
        + max(0.0, f["v_std"] - 0.18) * 1.5
        + max(0.0, f["edge_density"] - 0.06) * 2.0
    )
    if commodity == "potato":
        score += f["green_ratio"] * 1.0      # solanine greening
    if commodity == "tomato":
        score += f["mold_ratio"] * 0.6       # extra mold sensitivity
    return float(min(1.0, score))
