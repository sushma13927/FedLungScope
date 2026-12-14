"""
federated_train.py - Federated Averaging (FedAvg) across 3 isolated hospitals + 1 central server.

Pure NumPy/scikit-learn simulation (no multiprocessing -> safe in cloud containers).
Each round:
  1. Server broadcasts the global weights (coef_, intercept_).
  2. Every hospital trains an SGDClassifier(log_loss) on ITS OWN images only.
  3. Hospitals upload only (coef_, intercept_, n_samples). Images never leave the hospital.
  4. Server computes the sample-weighted average -> new global model.
Outputs: metrics/results.json and models/global_model.pkl
"""
import hashlib
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_recall_fscore_support)

from features import CLASSES, FOLDER_ALIASES, HOG_PARAMS, IMG_SIZE, extract_hog, load_image_any, preprocess

warnings.filterwarnings("ignore", category=ConvergenceWarning)
ROOT = Path(__file__).resolve().parent.parent
DATA, MODELS, METRICS = ROOT / "data", ROOT / "models", ROOT / "metrics"
HOSPITALS = ["hospital_1", "hospital_2", "hospital_3"]
ROUNDS, LOCAL_EPOCHS, ETA0, SEED = 8, 1, 0.1, 42
MAX_PER_CLASS = 300          # cap per class per client when real datasets are large
EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def load_split(folder):
    """Return HOG features, labels and SHA-256 hashes of the files in one hospital's folder."""
    X, y, hashes = [], [], []
    rng = np.random.default_rng(SEED)
    for sub in sorted(folder.iterdir()):
        if not sub.is_dir() or sub.name.lower() not in FOLDER_ALIASES:
            continue
        label = CLASSES.index(FOLDER_ALIASES[sub.name.lower()])
        files = sorted(p for p in sub.rglob("*") if p.suffix.lower() in EXTS)
        for i in rng.permutation(len(files))[:MAX_PER_CLASS]:
            rgb = load_image_any(files[i])
            if rgb is None:
                continue
            X.append(extract_hog(preprocess(rgb)))
            y.append(label)
            hashes.append(hashlib.sha256(files[i].read_bytes()).hexdigest())
    return np.array(X), np.array(y), hashes


def make_model(coef, intercept):
    """Wrap raw weight arrays in a scikit-learn classifier so predict_proba works."""
    clf = SGDClassifier(loss="log_loss")
    clf.classes_ = np.arange(len(CLASSES))
    clf.coef_, clf.intercept_ = coef.copy(), intercept.copy()
    clf.n_features_in_ = coef.shape[1]
    return clf


def local_update(coef, intercept, X, y, seed, epochs=LOCAL_EPOCHS):
    """Client-side training starting from the global weights. Returns new weights only."""
    clf = SGDClassifier(loss="log_loss", alpha=1e-4, learning_rate="constant", eta0=ETA0,
                        max_iter=epochs, tol=None, shuffle=True, random_state=seed)
    clf.fit(X, y, coef_init=coef, intercept_init=intercept)
    return clf.coef_.copy(), clf.intercept_.copy()


def scores(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {"accuracy": float(accuracy_score(y_true, y_pred)), "precision": float(p),
            "recall": float(r), "f1": float(f)}


def main():
    t0 = time.time()
    METRICS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    if not (DATA / "test").exists():
        raise SystemExit("No data found. Run: python src/generate_demo_data.py")

    print("Extracting HOG features (each hospital reads only its own folder)...")
    clients = {}
    for h in HOSPITALS:
        X, y, hs = load_split(DATA / h)
        clients[h] = {"X": X, "y": y, "hashes": set(hs)}
        print(f"  {h}: {len(y)} images, class counts {np.bincount(y, minlength=3).tolist()}")
    Xte, yte, _ = load_split(DATA / "test")
    n_feat = Xte.shape[1]
    print(f"  test: {len(yte)} images, {n_feat} HOG features each")

    # ------------------------------------------------------------- FedAvg loop
    gcoef, gint = np.zeros((len(CLASSES), n_feat)), np.zeros(len(CLASSES))
    rounds_log, wire_log = [], []
    for r in range(1, ROUNDS + 1):
        ups = []
        for i, h in enumerate(HOSPITALS):
            c, b = local_update(gcoef, gint, clients[h]["X"], clients[h]["y"], SEED + 100 * r + i)
            n = len(clients[h]["y"])
            ups.append((c, b, n))
            wire_log.append({"round": r, "client": h, "num_examples": n, "images_sent": 0,
                             "payload_bytes": int(c.nbytes + b.nbytes),
                             "coef_shape": list(c.shape), "intercept": [round(float(v), 4) for v in b],
                             "coef_preview": [round(float(v), 4) for v in c[0, :6]],
                             "weight_l2_norm": round(float(np.linalg.norm(c)), 4)})
        total = sum(n for _, _, n in ups)                                   # FedAvg (weighted mean)
        gcoef = sum(c * n for c, _, n in ups) / total
        gint = sum(b * n for _, b, n in ups) / total
        s = scores(yte, make_model(gcoef, gint).predict(Xte))
        rounds_log.append({"round": r, **s})
        print(f"  Round {r}/{ROUNDS}  acc={s['accuracy']:.3f}  f1={s['f1']:.3f}")

    final = make_model(gcoef, gint)
    y_pred = final.predict(Xte)
    p, r_, f, sup = precision_recall_fscore_support(yte, y_pred, labels=[0, 1, 2], zero_division=0)

    # ------------------------------------------------------------- local-only baselines
    hosp_info = []
    for i, h in enumerate(HOSPITALS):
        c, b = local_update(np.zeros_like(gcoef), np.zeros_like(gint), clients[h]["X"], clients[h]["y"],
                            SEED + i, epochs=ROUNDS)
        hosp_info.append({"name": h, "n_train": int(len(clients[h]["y"])),
                          "class_counts": np.bincount(clients[h]["y"], minlength=3).tolist(),
                          "local_only_accuracy": float(accuracy_score(yte, make_model(c, b).predict(Xte)))})

    overlaps = {f"{a} vs {b}": len(clients[a]["hashes"] & clients[b]["hashes"])
                for k, a in enumerate(HOSPITALS) for b in HOSPITALS[k + 1:]}
    results = {
        "labels": CLASSES,
        "data_source": "synthetic demo data" if (DATA / "DEMO_DATA.txt").exists() else "real dataset",
        "config": {"rounds": ROUNDS, "local_epochs": LOCAL_EPOCHS, "eta0": ETA0, "n_features": int(n_feat),
                   "model": "SGDClassifier(loss=log_loss)", "features": "HOG " + str(HOG_PARAMS),
                   "n_test": int(len(yte))},
        "final": scores(yte, y_pred),
        "per_class": [{"class": CLASSES[i], "precision": float(p[i]), "recall": float(r_[i]),
                       "f1": float(f[i]), "support": int(sup[i])} for i in range(3)],
        "confusion_matrix": confusion_matrix(yte, y_pred, labels=[0, 1, 2]).tolist(),
        "rounds": rounds_log,
        "hospitals": hosp_info,
        "privacy": {"raw_images_shared": 0, "shared_items": ["coef_", "intercept_", "num_examples"],
                    "payload_bytes_per_hospital_per_round": int(gcoef.nbytes + gint.nbytes),
                    "coef_shape": list(gcoef.shape), "dataset_overlap_between_hospitals": overlaps,
                    "wire_log": wire_log},
        "train_seconds": round(time.time() - t0, 2),
    }
    (METRICS / "results.json").write_text(json.dumps(results, indent=2))
    joblib.dump({"model": final, "classes": CLASSES, "img_size": IMG_SIZE}, MODELS / "global_model.pkl")
    print(f"\nFinal accuracy {results['final']['accuracy']:.3f} | saved models/global_model.pkl, "
          f"metrics/results.json | {results['train_seconds']}s")


if __name__ == "__main__":
    main()
