"""
features.py - image validation, preprocessing, HOG features and lung-opacity analysis.
Classic computer vision only (OpenCV + scikit-image). No deep learning.
"""
import cv2
import numpy as np
from PIL import Image
from skimage import exposure
from skimage.feature import hog

IMG_SIZE = 128
CLASSES = ["Normal", "Pneumonia", "Tuberculosis"]
FOLDER_ALIASES = {"normal": "Normal", "pneumonia": "Pneumonia",
                  "tuberculosis": "Tuberculosis", "tb": "Tuberculosis"}

# Approximate lung fields as ellipses (cx, cy, rx, ry) in normalised image coordinates.
# "Right" = the patient's right lung, which appears on the LEFT side of the image.
RIGHT_LUNG = (0.31, 0.50, 0.14, 0.29)
LEFT_LUNG = (0.69, 0.50, 0.14, 0.29)

HOG_PARAMS = dict(orientations=9, pixels_per_cell=(16, 16),
                  cells_per_block=(2, 2), block_norm="L2-Hys")
OPACITY_DELTA = 55  # brightness above the lung baseline (0-255) counted as "opaque"


# ----------------------------------------------------------------- loading / validation
def load_image_any(src):
    """Load a path / bytes / file-like object as an RGB uint8 array (None if it fails)."""
    try:
        img = Image.open(src)
        img.load()
        if img.mode in ("I;16", "I", "F"):  # 16-bit medical PNGs
            a = np.asarray(img, dtype=np.float32)
            a = 255 * (a - a.min()) / (np.ptp(a) + 1e-6)
            return np.stack([a.astype(np.uint8)] * 3, axis=-1)
        return np.array(img.convert("RGB"))
    except Exception:
        return None


def validate_xray(rgb):
    """Reject files that clearly are not grayscale chest radiographs. Returns (ok, message)."""
    if rgb is None:
        return False, "The file could not be decoded as an image."
    h, w = rgb.shape[:2]
    if min(h, w) < 64:
        return False, f"Image is too small ({w}x{h}px). Minimum is 64px."
    if not (0.5 <= w / h <= 2.0):
        return False, "Unusual aspect ratio. Chest X-rays are roughly square or portrait."
    a = rgb.astype(np.int16)
    chroma = float(np.mean(a.max(axis=2) - a.min(axis=2)))
    if chroma > 12:
        return False, (f"Colour image detected (colour score {chroma:.1f}). "
                       "X-rays are grayscale. Upload a radiograph, not a photo.")
    gray = a.mean(axis=2)
    if gray.std() < 12:
        return False, "Image has almost no contrast. It is blank or not an X-ray."
    return True, "Valid grayscale radiograph."


def preprocess(rgb, size=IMG_SIZE):
    """RGB -> grayscale -> resize -> robust contrast stretch. Returns uint8 (size x size)."""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    g = cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    lo, hi = np.percentile(g, (1, 99))
    g = np.clip((g - lo) / (hi - lo + 1e-6), 0, 1) * 255
    return g.astype(np.uint8)


# ----------------------------------------------------------------- HOG
def extract_hog(gray):
    """HOG feature vector (1764-d for 128x128 with the settings above)."""
    return hog(gray / 255.0, **HOG_PARAMS, visualize=False).astype(np.float32)


def hog_edge_map(gray):
    """HOG gradient visualisation (uint8) used as the 'edge map' in the UI."""
    _, img = hog(gray / 255.0, **HOG_PARAMS, visualize=True)
    return exposure.rescale_intensity(img, out_range=(0, 255)).astype(np.uint8)


# ----------------------------------------------------------------- lung opacity analysis
def _ellipse(size, p):
    cx, cy, rx, ry = p
    yy, xx = np.mgrid[0:size, 0:size] / size
    return ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0


def _zone_masks(size):
    """Six lung zones: {Right,Left} x {upper, mid, lower}."""
    yy = np.mgrid[0:size, 0:size][0] / size
    out = {}
    for side, p in (("Right", RIGHT_LUNG), ("Left", LEFT_LUNG)):
        lung, cy, ry = _ellipse(size, p), p[1], p[3]
        bands = (yy < cy - ry / 3, (yy >= cy - ry / 3) & (yy <= cy + ry / 3), yy > cy + ry / 3)
        for z, b in zip(("upper", "mid", "lower"), bands):
            out[f"{side} {z}"] = lung & b
    return out


def analyse_opacity(gray):
    """White-opacity ratio overall + per zone, number of focal regions, largest region size."""
    size = gray.shape[0]
    zm = _zone_masks(size)
    lung = np.logical_or.reduce(list(zm.values()))
    sm = cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32)
    thr = np.percentile(sm[lung], 25) + OPACITY_DELTA
    mask = ((sm > thr) & lung).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    areas = areas[areas >= 6]
    return {
        "ratio": float(mask.sum() / lung.sum()),
        "zones": {k: float(mask[m].mean()) for k, m in zm.items()},
        "n_regions": int(len(areas)),
        "largest_frac": float(areas.max() / lung.sum()) if len(areas) else 0.0,
        "mask": mask.astype(bool),
        "threshold": float(thr),
    }


def make_overlay(gray, mask, out=384):
    """Red opacity overlay + cyan lung-field outlines on the X-ray (RGB uint8)."""
    base = cv2.cvtColor(cv2.resize(gray, (out, out), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2RGB)
    m = cv2.resize(mask.astype(np.uint8), (out, out), interpolation=cv2.INTER_NEAREST).astype(bool)
    base[m] = (0.55 * base[m] + 0.45 * np.array([255, 40, 40])).astype(np.uint8)
    for p in (RIGHT_LUNG, LEFT_LUNG):
        cv2.ellipse(base, (int(p[0] * out), int(p[1] * out)), (int(p[2] * out), int(p[3] * out)),
                    0, 0, 360, (0, 220, 255), 1)
    return base
