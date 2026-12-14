"""
generate_demo_data.py - creates synthetic chest X-ray style images for the 3 hospitals + test set.

  python src/generate_demo_data.py                 # synthetic demo data (skips if data exists)
  python src/generate_demo_data.py --force         # regenerate synthetic data
  python src/generate_demo_data.py --split-real /path/to/kaggle   # split REAL images (folders
                                                   # NORMAL / PNEUMONIA / TUBERCULOSIS) into 3 hospitals + test
You can also drop real images manually into data/hospital_X/<NORMAL|PNEUMONIA|TUBERCULOSIS>/.

Synthetic anatomy: dark lung fields, bright heart/spine/diaphragm, faint ribs.
  Normal       -> clear lungs
  Pneumonia    -> lower/mid-zone patchy consolidation + haze (unilateral or bilateral)
  Tuberculosis -> upper-zone nodules, ring-shaped cavities, fibrotic streaks
Each hospital has a different scanner look (brightness/noise) and class mix (non-IID).
"""
import argparse
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

from features import CLASSES, FOLDER_ALIASES, LEFT_LUNG, RIGHT_LUNG

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
S = 256
YY, XX = np.mgrid[0:S, 0:S] / S
SPLITS = ["hospital_1", "hospital_2", "hospital_3", "test"]
# class priors [Normal, Pneumonia, TB], scanner (gain, offset, noise) per hospital
HOSP = {"hospital_1": ([0.50, 0.30, 0.20], (1.00, 0.00, 0.040)),
        "hospital_2": ([0.30, 0.45, 0.25], (0.92, 0.04, 0.055)),
        "hospital_3": ([0.25, 0.25, 0.50], (1.08, -0.03, 0.048))}
N_PER_HOSPITAL, N_TEST_PER_CLASS = 80, 30


def blob(cx, cy, sx, sy):
    return np.exp(-(((XX - cx) / sx) ** 2 + ((YY - cy) / sy) ** 2) / 2)


def ell(p, soft=6):
    cx, cy, rx, ry = p
    d = np.sqrt(((XX - cx) / rx) ** 2 + ((YY - cy) / ry) ** 2)
    return np.clip((1 - d) * soft, 0, 1)


def base_anatomy(rng):
    body = ell((0.5, 0.55, 0.40, 0.52), 8)
    img = 0.04 + body * (0.36 + 0.10 * YY)
    lungs = np.clip(ell(RIGHT_LUNG) + ell(LEFT_LUNG), 0, 1)
    img -= 0.22 * lungs
    for k in range(8):  # ribs
        y0 = 0.20 + 0.07 * k + rng.uniform(-0.01, 0.01)
        img += 0.07 * lungs * np.exp(-((YY - (y0 + 0.06 * np.abs(XX - 0.5))) / 0.009) ** 2)
    img += 0.12 * body * np.exp(-((XX - 0.5) / 0.025) ** 2)          # spine
    img += 0.28 * ell((0.50, 0.62, rng.uniform(0.06, 0.08), 0.12))     # heart / mediastinum
    img += 0.25 * body * np.clip((YY - 0.80) * 8, 0, 1)               # diaphragm
    v = np.zeros((S, S), np.float32)                                    # vessel markings
    for _ in range(14):
        p = RIGHT_LUNG if rng.random() < 0.5 else LEFT_LUNG
        x0, y0 = int((p[0] + rng.uniform(-.05, .05)) * S), int((p[1] + rng.uniform(-.2, .2)) * S)
        cv2.line(v, (x0, y0), (x0 + int(rng.integers(-25, 25)), y0 + int(rng.integers(8, 30))), 1.0, 1)
    img += 0.05 * cv2.GaussianBlur(v, (0, 0), 1.5) * lungs
    return img, lungs


def add_pneumonia(img, lungs, sev, rng):
    sides = {"R": [RIGHT_LUNG], "L": [LEFT_LUNG], "B": [RIGHT_LUNG, LEFT_LUNG]}[rng.choice(["R", "L", "B"], p=[.4, .3, .3])]
    layer = np.zeros((S, S))
    for p in sides:
        for _ in range(int(rng.integers(1, 3))):
            cx, cy = p[0] + rng.uniform(-.06, .06), p[1] + rng.uniform(0.0, .22)
            s = rng.uniform(.04, .08) * (0.6 + 0.8 * sev)
            layer += np.clip(1.6 * blob(cx, cy, s, s * rng.uniform(.8, 1.4)), 0, 1) * (0.20 + 0.30 * sev)
        layer += (0.03 + 0.08 * sev) * ell(p)                          # diffuse haze
    return img + layer * lungs


def add_tb(img, lungs, sev, rng):
    sides = {"R": [RIGHT_LUNG], "L": [LEFT_LUNG], "B": [RIGHT_LUNG, LEFT_LUNG]}[rng.choice(["R", "L", "B"], p=[.25, .25, .5])]
    layer, lines = np.zeros((S, S)), np.zeros((S, S), np.float32)
    for p in sides:
        for _ in range(int(rng.integers(3, 4 + int(7 * sev)))):         # upper-zone nodules
            layer += rng.uniform(.20, .40) * blob(p[0] + rng.uniform(-.08, .08), p[1] - rng.uniform(.08, .27),
                                                  rng.uniform(.012, .03), rng.uniform(.012, .03))
        if rng.random() < 0.3 + 0.5 * sev:                              # ring-shaped cavity
            cx, cy, r = p[0] + rng.uniform(-.06, .06), p[1] - rng.uniform(.12, .24), rng.uniform(.035, .06)
            d = np.sqrt((XX - cx) ** 2 + (YY - cy) ** 2)
            layer += 0.35 * np.exp(-((d - r) / 0.011) ** 2) - 0.05 * np.exp(-(d / (r * .6)) ** 2)
        for _ in range(int(2 + 4 * sev)):                               # fibrotic streaks apex -> hilum
            x0, y0 = int((p[0] + rng.uniform(-.06, .06)) * S), int((p[1] - rng.uniform(.18, .27)) * S)
            cv2.line(lines, (x0, y0), (int(0.5 * S + (x0 - 0.5 * S) * .6), y0 + int(rng.integers(20, 50))), 1.0, 2)
    layer += 0.18 * cv2.GaussianBlur(lines, (0, 0), 1.5)
    return img + layer * lungs


def make_image(cls, rng, scanner):
    img, lungs = base_anatomy(rng)
    sev = 0.15 + 0.85 * rng.beta(2, 2)                                  # some mild / borderline cases
    if cls == 1:
        img = add_pneumonia(img, lungs, sev, rng)
    elif cls == 2:
        img = add_tb(img, lungs, sev, rng)
    gain, off, noise = scanner
    img = img * gain + off + rng.normal(0, noise, img.shape)
    img = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 0.8)
    M = cv2.getRotationMatrix2D((S / 2, S / 2), rng.uniform(-3, 3), rng.uniform(.97, 1.03))
    M[:, 2] += rng.uniform(-4, 4, 2)
    img = cv2.warpAffine(img, M, (S, S), borderMode=cv2.BORDER_REPLICATE)
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def write_split(name, counts, scanner_fn, rng):
    for ci, n in enumerate(counts):
        folder = DATA / name / CLASSES[ci].upper()
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(int(n)):
            cv2.imwrite(str(folder / f"xray_{i + 1:04d}.png"), make_image(ci, rng, scanner_fn()))


def has_images(folder):
    return folder.exists() and any(p.suffix.lower() in {".png", ".jpg", ".jpeg"} for p in folder.rglob("*"))


def generate_synthetic(force):
    if not force and all(has_images(DATA / s) for s in SPLITS):
        print("Data already present - skipping (use --force to regenerate).")
        return
    for s in SPLITS:
        shutil.rmtree(DATA / s, ignore_errors=True)
    rng = np.random.default_rng(42)
    for h, (priors, scanner) in HOSP.items():
        write_split(h, np.round(np.array(priors) * N_PER_HOSPITAL), lambda s=scanner: s, rng)
    scanners = [v[1] for v in HOSP.values()]                            # test = mix of all scanners
    write_split("test", [N_TEST_PER_CLASS] * 3, lambda: scanners[rng.integers(0, 3)], rng)
    (DATA / "DEMO_DATA.txt").write_text("synthetic")
    print(f"Synthetic data written to {DATA}")


def split_real(src):
    """Split a real dataset folder (NORMAL/PNEUMONIA/TUBERCULOSIS) into 3 hospitals + test."""
    (DATA / "DEMO_DATA.txt").unlink(missing_ok=True)
    random.seed(42)
    for sub in Path(src).iterdir():
        if not sub.is_dir() or sub.name.lower() not in FOLDER_ALIASES:
            continue
        cls = FOLDER_ALIASES[sub.name.lower()].upper()
        files = [p for p in sub.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
        random.shuffle(files)
        n_test = max(1, int(0.2 * len(files)))
        for i, f in enumerate(files):
            dest = "test" if i < n_test else SPLITS[i % 3]
            (DATA / dest / cls).mkdir(parents=True, exist_ok=True)
            shutil.copy(f, DATA / dest / cls / f"{sub.name}_{i}{f.suffix}")
        print(f"{cls}: {len(files)} images split")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--split-real", metavar="PATH")
    a = ap.parse_args()
    split_real(a.split_real) if a.split_real else generate_synthetic(a.force)
