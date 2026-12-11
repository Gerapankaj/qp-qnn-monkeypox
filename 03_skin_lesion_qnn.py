"""Dataset 3 - Monkeypox Skin Lesion Dataset (nafin59)
228 original 224x224 photos (102 Monkeypox, 126 Others = chickenpox/measles) + ~3,000 augmented copies.
Task: binary image classification  Monkeypox vs Others.

Leakage guard: file names encode the patient (M01_02 = patient M01, photo 2; M01_02_05 = augmented copy).
We split by PATIENT, train on train-patient originals + their augmented copies, and test only on
ORIGINAL photos of unseen patients. With only 228 originals a single split gives ~50 test photos, so we use
5-fold patient-grouped cross-validation: every original photo is tested exactly once, by a model that
never saw that patient.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).parent))
from common.qnn import RESULTS, _plot, reduce_and_scale, run_all_models  # noqa: E402

BASE = Path(__file__).parent / "monkeypox-skin-lesion-dataset"
ORIG = {"Monkey Pox": 1, "Others": 0}
AUG = {"Monkeypox_augmented": 1, "Others_augmented": 0}
N_QUBITS = 8
N_FOLDS = 5
SIZE = 32
MAX_AUG_PER_PHOTO = 6


def features(path):
    """32x32 RGB thumbnail (colour + coarse shape) + 16-bin HSV histograms (colour distribution)."""
    im = Image.open(path).convert("RGB")
    thumb = np.asarray(im.resize((SIZE, SIZE), Image.BILINEAR), dtype=np.float32).ravel() / 255.0
    hsv = np.asarray(im.convert("HSV"), dtype=np.float32)
    hists = [np.histogram(hsv[..., c], bins=16, range=(0, 255), density=True)[0] for c in range(3)]
    return np.concatenate([thumb] + hists)


def patient_id(name):
    return re.match(r"(N?M\d+)", name).group(1)


def photo_id(name):
    return re.match(r"(N?M\d+_\d+)", name).group(1)


# ---------------- 1. Load ----------------
orig = [(p, lab) for folder, lab in ORIG.items()
        for p in sorted((BASE / "Original Images/Original Images" / folder).glob("*.jpg"))]
aug = [(p, lab) for folder, lab in AUG.items()
       for p in sorted((BASE / "Augmented Images/Augmented Images" / folder).glob("*.jpg"))]
print("original photos:", len(orig), "| augmented photos:", len(aug))

# ---------------- 2. Features for every image (computed once) ----------------
feat_cache = {p: features(p) for p, _ in orig + aug}
print("raw feature length per image:", len(next(iter(feat_cache.values()))))
groups = [patient_id(p.name) for p, _ in orig]
labels = np.array([lab for _, lab in orig])
print("patients:", len(set(groups)))

# ---------------- 3. 5-fold patient-grouped CV ----------------
folds = []
cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=7)
for k, (tr_idx, te_idx) in enumerate(cv.split(np.zeros(len(orig)), labels, groups), 1):
    train_photos = {photo_id(orig[i][0].name) for i in tr_idx}
    train_files, per_photo = [orig[i] for i in tr_idx], {}
    for p, lab in aug:                               # add augmented copies of TRAIN photos only
        pid = photo_id(p.name)
        if pid in train_photos and per_photo.get(pid, 0) < MAX_AUG_PER_PHOTO:
            per_photo[pid] = per_photo.get(pid, 0) + 1
            train_files.append((p, lab))
    test_files = [orig[i] for i in te_idx]
    Xtr = np.stack([feat_cache[p] for p, _ in train_files]); ytr = np.array([l for _, l in train_files])
    Xte = np.stack([feat_cache[p] for p, _ in test_files]); yte = np.array([l for _, l in test_files])
    Xtr, Xte, explained = reduce_and_scale(Xtr, Xte, N_QUBITS)
    print("\n######## fold %d/%d: train %d imgs (orig+aug), test %d original photos, PCA-8 keeps %.1f%% ########"
          % (k, N_FOLDS, len(Xtr), len(Xte), 100 * explained))
    folds.append(run_all_models("03 Skin Lesion fold %d" % k, Xtr, Xte, ytr, yte, ["others", "monkeypox"],
                                qnn_kwargs=dict(n_layers=3, epochs=25, batch_size=32, lr=0.05), save=False))

# ---------------- 4. Aggregate ----------------
summary = []
for m in range(len(folds[0]["results"])):
    rows = [f["results"][m] for f in folds]
    summary.append({"model": rows[0]["model"],
                    **{"%s_mean" % key: round(float(np.mean([r[key] for r in rows])), 4) for key in ("accuracy", "f1_macro", "roc_auc")},
                    **{"%s_std" % key: round(float(np.std([r[key] for r in rows])), 4) for key in ("accuracy", "f1_macro", "roc_auc")},
                    "confusion_matrix": np.sum([r["confusion_matrix"] for r in rows], axis=0).tolist(),
                    "trainable_params": rows[0]["trainable_params"]})
maj = float(np.mean([f["majority_class_baseline_acc"] for f in folds]))
out = {"dataset": "03 Skin Lesion - Monkeypox vs Others", "labels": ["others", "monkeypox"],
       "evaluation": "%d-fold patient-grouped CV; test = original photos of unseen patients" % N_FOLDS,
       "n_qubits": N_QUBITS, "majority_class_baseline_acc": round(maj, 4), "summary": summary,
       "per_fold": [{"fold": i + 1, "n_train": f["n_train"], "n_test": f["n_test"], "results": f["results"]}
                    for i, f in enumerate(folds)]}
(RESULTS / "03_skin_lesion_-_monkeypox_vs_others.json").write_text(json.dumps(out, indent=2))
pooled = [dict(summary[0], confusion_matrix=summary[0]["confusion_matrix"])]
_plot("03_skin_lesion_-_monkeypox_vs_others", "03 Skin Lesion (QNN curve = fold 1, matrix = all folds)",
      folds[0]["qnn_history"], pooled, ["others", "monkeypox"])
print("\n===== %d-fold CV summary (mean +- std) =====" % N_FOLDS)
for r in summary:
    print("  %-34s acc=%.3f+-%.3f  f1=%.3f  auc=%.3f" % (r["model"], r["accuracy_mean"], r["accuracy_std"], r["f1_macro_mean"], r["roc_auc_mean"]))
print("  %-34s acc=%.3f" % ("Majority-class baseline", maj))
