# %% [markdown]
# # QFA-Net: Hybrid **Quantum Fidelity Attention** Network for Monkeypox Skin-Lesion Classification
#
# **Run on Google Colab → Runtime → Change runtime type → T4 GPU → Run all.**
# The dataset is downloaded automatically (no upload, no Kaggle login needed).
#
# ### The proposed model (only the proposed model is trained, as requested)
# ```
# image 224×224 ─► ConvNeXt-Tiny (ImageNet, fine-tuned) ─► 7×7×768 feature map ─► 1×1 conv ─► 49 tokens (d=128) + [CLS]
#                                                                                                  │
#                         ┌──────────────────── Hybrid Quantum-Classical Attention block ─────────┴───────────────┐
#                         │  classical branch:  multi-head self-attention  (softmax(QKᵀ/√d)V)                      │
#                         │  quantum branch:    Quantum Fidelity Self-Attention (QFSA), 2 heads × 6 qubits         │
#                         │       q_i, k_j ─► angles ─► data re-uploading circuit U(x;θ) ─► |ψ(q_i)⟩, |ψ(k_j)⟩      │
#                         │       score_ij = |⟨ψ(q_i)|ψ(k_j)⟩|²   (quantum-state fidelity kernel)                   │
#                         │       A = softmax(score / τ)   (τ learnable)                                           │
#                         │       value_j = Pauli observables ⟨Z_a⟩, ⟨Z_a Z_a+1⟩ measured on the SAME key state     │
#                         │  learned token-wise gate  g = σ(W[h; c; q])    out = g·quantum + (1−g)·classical         │
#                         └───────────────────────────────────────────────────────────────────────────────────────┘
#                                                                         ─► LayerNorm(CLS) ─► Linear ─► {Others, Monkeypox}
# ```
# **What is new (scientific contribution)**
# 1. **Fidelity attention:** attention scores are the overlap of two quantum states (a quantum kernel) instead of a dot product.
#    The key state is used twice: its fidelity with the query gives the *score* and its Pauli measurements give the *value*.
# 2. **Gated hybrid fusion:** a learned token-wise gate decides how much each token relies on the quantum or classical branch.
#    The gate values are recorded, so the use of the quantum branch is *measured*, not assumed.
# 3. **GPU-native exact state-vector simulator** in PyTorch (batched over thousands of tokens), verified against analytic
#    results, the parameter-shift rule and (optionally) PennyLane, so gradients are the same as on an ideal quantum device.
#
# ### Evidence protocol
# * **5-fold patient-grouped cross-validation × 5 seeds = 25 independent runs.** Splits are by **patient**; test sets use
#   **original photos of unseen patients only**; augmented copies of a patient are used only if that patient is in training.
# * Inner validation split (by patient) for early stopping → test set is touched once per run.
# * **Data augmentation:** offline augmented copies (from the dataset, train patients only) + online augmentation
#   (random resized crop, flips, rotation, colour jitter, blur, random erasing) + horizontal-flip TTA at test time.
# * **Checkpoints** on Google Drive every epoch (model, optimiser, scheduler, AMP scaler, RNG states). Re-running the
#   notebook resumes the unfinished run and skips finished ones.
# * Metrics: accuracy, balanced accuracy, precision, sensitivity, specificity, F1, ROC-AUC, MCC, Cohen's κ, Brier, ECE;
#   mean ± std and 95 % t-CI over 25 runs; 5-seed ensemble with patient-cluster bootstrap CI.
# * Quantum-branch analysis: gate statistics + inference-time knock-out (quantum path off / classical path off),
#   Wilcoxon signed-rank test over the 25 runs.
# * **5 XAI methods:** Grad-CAM, Grad-CAM++, Integrated Gradients, SmoothGrad, Occlusion — plus the model's own
#   **quantum-attention map**. Faithfulness is scored with deletion / insertion AUC against a random-saliency baseline.
#
# **Honest scope:** the quantum circuits are *simulated exactly* (no hardware noise). Results show what this hybrid model
# achieves; they are not a claim of quantum advantage. A retrained classical-only ablation is available via
# `BRANCH_MODE` but is not run by default (only the proposed model was requested).

# %% [markdown]
# ## 1. Environment, Google Drive, configuration

# %%
import os, sys, json, math, time, random, re, shutil, zipfile, subprocess, warnings
from pathlib import Path

warnings.filterwarnings("ignore")
IN_COLAB = "google.colab" in sys.modules
SMOKE = os.environ.get("QFA_SMOKE", "0") == "1"   # tiny local test run; leave off in Colab

if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", "kagglehub", "pennylane"], check=False)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision import transforms as T
from PIL import Image
import matplotlib
if not IN_COLAB:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, matthews_corrcoef, cohen_kappa_score, confusion_matrix,
                             brier_score_loss)
from scipy import stats

DEVICE = torch.device("cuda" if torch.cuda.is_available()
                      else "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
                      else "cpu")
AMP_DEV = "cuda" if DEVICE.type == "cuda" else "cpu"    # autocast device type (AMP is used on CUDA only)
print("torch", torch.__version__, "| torchvision", torchvision.__version__, "| device:", DEVICE,
      "|", torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "CPU")

# ---------------- configuration ----------------
PROJECT_DIR = Path("/content/drive/MyDrive/QAttn_Hybrid_Monkeypox" if IN_COLAB
                   else os.environ.get("QFA_OUT", "./runs"))
DATA_ZIP_ON_DRIVE = Path("/content/drive/MyDrive/monkeypox-skin-lesion-dataset.zip")  # optional, used if present
KAGGLE_SLUG = "nafin59/monkeypox-skin-lesion-dataset"                                  # automatic download
LOCAL_DATA_DIR = os.environ.get("QFA_DATA", "")                                         # optional local folder

N_FOLDS = 5
SEEDS = [0, 1, 2, 3, 4]
FOLD_SPLIT_SEED = 42
IMG_SIZE = 224
MAX_AUG_PER_PHOTO = 6          # offline augmented copies per training photo (train patients only)
BATCH_SIZE = int(os.environ.get("QFA_BATCH", 32))
EPOCHS = int(os.environ.get("QFA_EPOCHS", 30))
PATIENCE = 8                   # early stopping on inner-validation AUC
WARMUP_EPOCHS = 1
LR_BACKBONE, LR_HEAD, LR_QUANTUM = 1e-4, 5e-4, 5e-3
WEIGHT_DECAY = 0.05
LABEL_SMOOTHING = 0.05
USE_AMP = DEVICE.type == "cuda"
TTA = True

BACKBONE = os.environ.get("QFA_BACKBONE", "convnext_tiny")   # or "efficientnet_b0" (lighter)
PRETRAINED = True
D_MODEL = 128
N_QUBITS = 6
N_QLAYERS = 3                  # data re-uploading layers
N_QHEADS = 2
N_CHEADS = 4
N_BLOCKS = 1
TAU0 = 0.1
BRANCH_MODE = "hybrid"         # proposed model. ("classical" / "quantum" only for optional retrained ablations)

XAI_SEED = 0
XAI_N_PER_FOLD = 20
CROSSCHECK_PENNYLANE = True
KEEP_LAST_CKPT = False         # delete the large resume checkpoint once a run is finished (saves Drive space)
NUM_WORKERS = 2 if IN_COLAB else 0

if SMOKE:
    SEEDS, EPOCHS, MAX_AUG_PER_PHOTO, PRETRAINED, XAI_N_PER_FOLD = [0], 1, 1, False, 2
    RUN_FOLDS = [0]
else:
    RUN_FOLDS = list(range(N_FOLDS))

CKPT_DIR, FIG_DIR, RES_DIR = PROJECT_DIR / "checkpoints", PROJECT_DIR / "figures", PROJECT_DIR / "results"
for d in (CKPT_DIR, FIG_DIR, RES_DIR):
    d.mkdir(parents=True, exist_ok=True)
CONFIG = {k: (str(v) if isinstance(v, Path) else v) for k, v in dict(globals()).items()
          if k.isupper() and isinstance(v, (int, float, str, bool, list, Path))}
json.dump(CONFIG, open(PROJECT_DIR / "config.json", "w"), indent=2)
print("outputs ->", PROJECT_DIR)

# %% [markdown]
# ## 2. Dataset: automatic download + patient-grouped folds
# Monkeypox Skin Lesion Dataset (MSLD): 228 original photos (102 Monkeypox, 126 Others: chickenpox, measles…) and
# 3,192 augmented copies. File names encode the patient (`M01_02_05` = patient M01, photo 2, augmented copy 5),
# which is what makes a leak-free patient-level split possible.

# %%
def _find_dataset_root(root: Path):
    for p in root.rglob("Monkey Pox"):
        if p.is_dir() and "Original" in p.parent.name:
            aug = next((q for q in root.rglob("Monkeypox_augmented") if q.is_dir()), None)
            return p.parent, (aug.parent if aug else None)
    return None


def get_dataset():
    candidates = []
    if LOCAL_DATA_DIR:
        candidates.append(Path(LOCAL_DATA_DIR))
    if IN_COLAB and DATA_ZIP_ON_DRIVE.exists():
        out = Path("/content/msld")
        if not out.exists():
            zipfile.ZipFile(DATA_ZIP_ON_DRIVE).extractall(out)
        candidates.append(out)
    for c in candidates:
        found = _find_dataset_root(c)
        if found:
            return found
    import kagglehub  # public dataset: no API key needed
    path = Path(kagglehub.dataset_download(KAGGLE_SLUG))
    found = _find_dataset_root(path)
    if not found:
        raise FileNotFoundError(f"MSLD folders not found under {path}")
    return found


ORIG_DIR, AUG_DIR = get_dataset()
print("originals:", ORIG_DIR, "\naugmented:", AUG_DIR)

ORIG_CLASSES = {"Monkey Pox": 1, "Others": 0}
AUG_CLASSES = {"Monkeypox_augmented": 1, "Others_augmented": 0}
CLASS_NAMES = ["Others", "Monkeypox"]
patient_of = lambda n: re.match(r"(N?M\d+)", n).group(1)
photo_of = lambda n: re.match(r"(N?M\d+_\d+)", n).group(1)

rows = []
for folder, lab in ORIG_CLASSES.items():
    for p in sorted((ORIG_DIR / folder).glob("*.jpg")):
        rows.append(dict(path=str(p), name=p.name, label=lab, patient=patient_of(p.name), photo=photo_of(p.name), aug=False))
if AUG_DIR is not None:
    for folder, lab in AUG_CLASSES.items():
        for p in sorted((AUG_DIR / folder).glob("*.jpg")):
            rows.append(dict(path=str(p), name=p.name, label=lab, patient=patient_of(p.name), photo=photo_of(p.name), aug=True))
META = pd.DataFrame(rows)
ORIG = META[~META.aug].reset_index(drop=True)
AUGM = META[META.aug].reset_index(drop=True)
print(f"original photos: {len(ORIG)} ({ORIG.label.sum()} Monkeypox / {(1 - ORIG.label).sum()} Others), "
      f"patients: {ORIG.patient.nunique()}, augmented copies: {len(AUGM)}")

# outer folds: patient-grouped, stratified, FIXED for all seeds
sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=FOLD_SPLIT_SEED)
ORIG["fold"] = -1
for f, (_, te) in enumerate(sgkf.split(ORIG, ORIG.label, ORIG.patient)):
    ORIG.loc[te, "fold"] = f
ORIG.to_csv(RES_DIR / "folds.csv", index=False)
print(ORIG.groupby("fold").agg(images=("name", "size"), monkeypox=("label", "sum"), patients=("patient", "nunique")))


def fold_split(fold):
    """train (originals + their augmented copies), inner-val (originals), test (originals). All patient-disjoint."""
    te = ORIG[ORIG.fold == fold]
    tr_all = ORIG[ORIG.fold != fold].reset_index(drop=True)
    inner = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=100 + fold)
    tr_i, va_i = next(inner.split(tr_all, tr_all.label, tr_all.patient))
    tr, va = tr_all.iloc[tr_i], tr_all.iloc[va_i]
    aug = AUGM[AUGM.photo.isin(set(tr.photo))].sort_values("name").groupby("photo").head(MAX_AUG_PER_PHOTO)
    train = pd.concat([tr, aug], ignore_index=True)
    assert not (set(train.patient) & set(va.patient)) and not (set(train.patient) & set(te.patient))
    assert not (set(va.patient) & set(te.patient))
    return train, va.reset_index(drop=True), te.reset_index(drop=True)


# image cache in RAM (all images are 224x224 jpgs; ~0.5 GB)
t0 = time.time()
CACHE = {}
for p in META.path:
    im = Image.open(p).convert("RGB")
    if im.size != (IMG_SIZE, IMG_SIZE):
        im = im.resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC)
    CACHE[p] = np.asarray(im, dtype=np.uint8)
print(f"cached {len(CACHE)} images in {time.time() - t0:.0f}s")

# %% [markdown]
# ## 3. GPU state-vector quantum simulator (PyTorch) + correctness tests
# Wire 0 is the most significant bit (same convention as PennyLane). One layer of the data re-uploading circuit:
# `RY(w·x + θ_y) → RZ(θ_z)` on every qubit, then a ring of CNOTs. Every gate is applied exactly to the full state vector,
# so autograd gradients equal the parameter-shift gradients of an ideal quantum device (verified below).

# %%
def _bits(n):
    idx = torch.arange(2 ** n)
    return torch.stack([(idx >> (n - 1 - q)) & 1 for q in range(n)], 1)  # (2^n, n)


def _cnot_perm(n, c, t):
    idx = torch.arange(2 ** n)
    return idx ^ (((idx >> (n - 1 - c)) & 1) << (n - 1 - t))


class ReuploadCircuit(nn.Module):
    """n-qubit data re-uploading variational circuit, batched over N inputs.
    The state is kept as two real tensors (re, im) of shape (N, 2^n): exact complex arithmetic that runs on any
    backend (CUDA, Apple MPS, CPU)."""

    def __init__(self, n, L):
        super().__init__()
        self.n, self.L, self.dim = n, L, 2 ** n
        self.w = nn.Parameter(1.0 + 0.05 * torch.randn(L, n))
        self.ty = nn.Parameter(0.1 * torch.randn(L, n))
        self.tz = nn.Parameter(0.1 * torch.randn(L, n))
        ring = torch.arange(self.dim)
        for q in range(n if n > 1 else 0):
            ring = ring[_cnot_perm(n, q, (q + 1) % n)]
        self.register_buffer("ring", ring, persistent=False)
        z = (1 - 2 * _bits(n)).float()
        self.register_buffer("zsign", z, persistent=False)
        self.register_buffer("zz", z * z.roll(-1, dims=1), persistent=False)

    @staticmethod
    def apply_1q(sr, si, Ur, Ui, q, n):
        """(Ur + i Ui)(sr + i si) on wire q."""
        N = sr.shape[0]
        a, b = sr.view(N, 2 ** q, 2, -1), si.view(N, 2 ** q, 2, -1)
        e = lambda U, s: torch.einsum("bkm,bimj->bikj", U, s)
        return (e(Ur, a) - e(Ui, b)).reshape(N, -1), (e(Ur, b) + e(Ui, a)).reshape(N, -1)

    @staticmethod
    def ry_rz(theta, phi):
        """U = RZ(phi) @ RY(theta) = [[e c, -e s], [e* s, e* c]], e = exp(-i phi/2). Returns (Ur, Ui), each (N, 2, 2)."""
        c, s = torch.cos(theta / 2), torch.sin(theta / 2)
        er, ei = torch.cos(phi / 2), -torch.sin(phi / 2)
        Ur = torch.stack([torch.stack([er * c, -er * s], -1), torch.stack([er * s, er * c], -1)], -2)
        Ui = torch.stack([torch.stack([ei * c, -ei * s], -1), torch.stack([-ei * s, -ei * c], -1)], -2)
        return Ur, Ui

    def forward(self, x):
        N, n = x.shape[0], self.n
        sr = torch.zeros(N, self.dim, device=x.device, dtype=x.dtype)
        sr[:, 0] = 1
        si = torch.zeros_like(sr)
        for l in range(self.L):
            theta = x * self.w[l] + self.ty[l]
            phi = self.tz[l].expand(N, n)
            for q in range(n):
                Ur, Ui = self.ry_rz(theta[:, q], phi[:, q])
                sr, si = self.apply_1q(sr, si, Ur, Ui, q, n)
            sr, si = sr[:, self.ring], si[:, self.ring]
        return sr, si

    def observables(self, sr, si):
        p = sr ** 2 + si ** 2
        return torch.cat([p @ self.zsign, p @ self.zz], -1)  # <Z_a>, <Z_a Z_a+1>


def quantum_selftests():
    torch.manual_seed(0)
    report = {}
    # (a) 1 qubit, 1 layer: <Z> = cos(theta)
    c1 = ReuploadCircuit(1, 1)
    with torch.no_grad():
        c1.w.fill_(1); c1.ty.zero_(); c1.tz.fill_(0.7)
    th = torch.linspace(-3, 3, 7)[:, None]
    zexp = c1.observables(*c1(th))[:, 0]
    report["analytic_<Z>=cos(theta)_maxerr"] = float((zexp - torch.cos(th[:, 0])).abs().max())
    # (b) RY(pi/2) on wire 0, then CNOT(0,1), CNOT(1,0):  |00> -> (|00>+|10>)/√2 -> (|00>+|11>)/√2 -> (|00>+|01>)/√2
    c2 = ReuploadCircuit(2, 1)
    with torch.no_grad():
        c2.w.zero_(); c2.ty.copy_(torch.tensor([[math.pi / 2, 0.0]])); c2.tz.zero_()
    sr, si = c2(torch.zeros(1, 2))
    p = (sr ** 2 + si ** 2)[0]
    report["entangling_ring_probs_err"] = float((p - torch.tensor([0.5, 0.5, 0, 0])).abs().max())
    # (c) norm preservation (unitarity) for random inputs
    c6 = ReuploadCircuit(N_QUBITS, N_QLAYERS)
    x = (torch.rand(64, N_QUBITS) - 0.5) * 2 * math.pi
    sr, si = c6(x)
    report["norm_err"] = float(((sr ** 2 + si ** 2).sum(1) - 1).abs().max())
    # (d) autograd gradient == parameter-shift rule (the gradient a real quantum device would measure)
    xi = x[:1]
    def f(shift):
        with torch.no_grad():
            old = c6.ty[1, 2].item(); c6.ty[1, 2] += shift
            v = c6.observables(*c6(xi))[0, 0].item(); c6.ty[1, 2] = old
        return v
    c6.zero_grad()
    c6.observables(*c6(xi))[0, 0].backward()
    ps = (f(math.pi / 2) - f(-math.pi / 2)) / 2
    report["autograd_vs_parameter_shift_err"] = abs(c6.ty.grad[1, 2].item() - ps)
    # (e) optional cross-check against PennyLane default.qubit
    if CROSSCHECK_PENNYLANE:
        try:
            import pennylane as qml
            n, L = N_QUBITS, N_QLAYERS
            dev = qml.device("default.qubit", wires=n)
            W, TY, TZ = (t.detach().double().numpy() for t in (c6.w, c6.ty, c6.tz))

            @qml.qnode(dev)
            def circ(xv):
                for l in range(L):
                    for q in range(n):
                        qml.RY(xv[q] * W[l, q] + TY[l, q], wires=q)
                        qml.RZ(TZ[l, q], wires=q)
                    for q in range(n):
                        qml.CNOT(wires=[q, (q + 1) % n])
                return qml.state()
            ours = (sr + 1j * si).detach().numpy()
            errs = [np.abs(np.asarray(circ(x[i].double().numpy())) - ours[i]).max() for i in range(8)]
            report["pennylane_state_maxerr"] = float(max(errs))
        except Exception as e:
            report["pennylane_state_maxerr"] = f"skipped ({type(e).__name__})"
    for k, v in report.items():
        print(f"  {k:40s} {v}")
    numeric = [v for v in report.values() if isinstance(v, float)]
    assert all(v < 1e-4 for v in numeric), "quantum simulator self-test FAILED"
    print("quantum simulator self-tests PASSED")
    return report


QTESTS = quantum_selftests()
json.dump(QTESTS, open(RES_DIR / "quantum_selftests.json", "w"), indent=2)

# %% [markdown]
# ## 4. The proposed model: QFA-Net

# %%
class QuantumFidelityAttention(nn.Module):
    """score_ij = |<psi(q_i)|psi(k_j)>|^2 ; A = softmax(score/tau) ; value_j = Pauli observables of |psi(k_j)>."""

    def __init__(self, d, n_qubits, n_layers, n_heads, tau0):
        super().__init__()
        self.H, self.n = n_heads, n_qubits
        self.qk = nn.Linear(d, 2 * n_heads * n_qubits)
        self.circuits = nn.ModuleList([ReuploadCircuit(n_qubits, n_layers) for _ in range(n_heads)])
        self.log_tau = nn.Parameter(torch.full((n_heads,), math.log(tau0)))
        self.out = nn.Linear(n_heads * 2 * n_qubits, d)

    def forward(self, x):
        B, Tn, _ = x.shape
        ang = math.pi * torch.tanh(self.qk(x)).view(B, Tn, 2, self.H, self.n)
        outs, maps = [], []
        for h, circ in enumerate(self.circuits):
            a = ang[:, :, :, h].permute(2, 0, 1, 3).reshape(2 * B * Tn, self.n)
            sr, si = circ(a)
            sr, si = sr.view(2, B, Tn, -1), si.view(2, B, Tn, -1)
            qr, qi, kr, ki = sr[0], si[0], sr[1], si[1]
            ein = lambda u, v: torch.einsum("bti,bsi->bts", u, v)
            ov_re, ov_im = ein(qr, kr) + ein(qi, ki), ein(qr, ki) - ein(qi, kr)   # <psi_q|psi_k>
            fid = ov_re ** 2 + ov_im ** 2                                         # in [0, 1]
            tau = self.log_tau[h].clamp(math.log(0.01), 0.0).exp()
            A = torch.softmax(fid / tau, dim=-1)
            outs.append(A @ circ.observables(kr, ki))
            maps.append(A)
        return self.out(torch.cat(outs, -1)), torch.stack(maps, 1)   # (B,T,d), (B,H,T,T)


class HybridQuantumAttentionBlock(nn.Module):
    def __init__(self, d, n_cheads, n_qubits, n_qlayers, n_qheads, tau0, mode="hybrid"):
        super().__init__()
        self.mode = mode
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.mhsa = nn.MultiheadAttention(d, n_cheads, dropout=0.1, batch_first=True)
        self.qfa = QuantumFidelityAttention(d, n_qubits, n_qlayers, n_qheads, tau0)
        self.gate = nn.Linear(3 * d, d)
        nn.init.zeros_(self.gate.weight); nn.init.zeros_(self.gate.bias)    # g = 0.5 at start
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(0.1), nn.Linear(4 * d, d))
        self.force_gate = None

    def forward(self, x):
        h = self.ln1(x)
        c, _ = self.mhsa(h, h, h, need_weights=False)
        with torch.autocast(device_type="cuda" if x.is_cuda else "cpu", enabled=False):
            q, A = self.qfa(h.float())
        q = q.to(h.dtype)
        g = torch.sigmoid(self.gate(torch.cat([h, c, q], -1)))
        if self.mode == "classical":
            g = torch.zeros_like(g)
        elif self.mode == "quantum":
            g = torch.ones_like(g)
        if self.force_gate is not None:                  # inference-time knock-out analysis
            g = torch.full_like(g, float(self.force_gate))
        x = x + g * q + (1 - g) * c
        x = x + self.ffn(self.ln2(x))
        return x, g, A


class QFANet(nn.Module):
    def __init__(self, backbone=BACKBONE, pretrained=PRETRAINED, d=D_MODEL, n_blocks=N_BLOCKS, mode=BRANCH_MODE):
        super().__init__()
        if backbone == "convnext_tiny":
            w = torchvision.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
            self.backbone, C = torchvision.models.convnext_tiny(weights=w).features, 768
        elif backbone == "efficientnet_b0":
            w = torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
            self.backbone, C = torchvision.models.efficientnet_b0(weights=w).features, 1280
        else:
            raise ValueError(backbone)
        g = IMG_SIZE // 32
        self.proj = nn.Conv2d(C, d, 1)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(0.02 * torch.randn(1, 1 + g * g, d))
        self.blocks = nn.ModuleList([HybridQuantumAttentionBlock(d, N_CHEADS, N_QUBITS, N_QLAYERS, N_QHEADS, TAU0, mode)
                                     for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(d, 2))
        self.keep_feat, self.feat = False, None

    def set_force_gate(self, v):
        for b in self.blocks:
            b.force_gate = v

    def forward(self, x, return_aux=False):
        f = self.backbone(x)
        if self.keep_feat:
            f.retain_grad(); self.feat = f
        t = self.proj(f).flatten(2).transpose(1, 2)
        t = torch.cat([self.cls.expand(t.shape[0], -1, -1), t], 1) + self.pos
        gates, qmaps = [], []
        for blk in self.blocks:
            t, gt, A = blk(t)
            gates.append(gt); qmaps.append(A)
        logits = self.head(self.norm(t[:, 0]))
        return (logits, dict(gates=gates, qmaps=qmaps)) if return_aux else logits


_m = QFANet(pretrained=False)
n_all = sum(p.numel() for p in _m.parameters())
n_q = sum(p.numel() for n, p in _m.named_parameters() if ".circuits." in n)
print(f"QFA-Net parameters: {n_all / 1e6:.2f} M total | {n_q} quantum-circuit parameters "
      f"({N_QHEADS} heads x {N_QUBITS} qubits x {N_QLAYERS} re-uploading layers)")
with torch.no_grad():
    lo, aux = _m(torch.randn(2, 3, IMG_SIZE, IMG_SIZE), return_aux=True)
print("forward OK:", tuple(lo.shape), "| quantum attention map:", tuple(aux["qmaps"][0].shape))
del _m

# %% [markdown]
# ## 5. Data augmentation, loaders, metrics

# %%
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
TF_TRAIN = T.Compose([
    T.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0), ratio=(0.85, 1.18)),
    T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(20),
    T.ColorJitter(0.2, 0.2, 0.15, 0.02),
    T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.2),
    T.ToTensor(), T.Normalize(MEAN, STD), T.RandomErasing(p=0.2, scale=(0.02, 0.12)),
])
TF_EVAL = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])


class LesionDS(torch.utils.data.Dataset):
    def __init__(self, df, tf):
        self.paths, self.labels, self.tf = list(df.path), list(df.label), tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.fromarray(CACHE[self.paths[i]])), self.labels[i], i


def make_loader(df, train, gen=None):
    return torch.utils.data.DataLoader(LesionDS(df, TF_TRAIN if train else TF_EVAL), batch_size=BATCH_SIZE,
                                       shuffle=train, drop_last=train and len(df) > BATCH_SIZE, generator=gen,
                                       num_workers=NUM_WORKERS, pin_memory=DEVICE.type == "cuda")


def compute_metrics(y, p, thr=0.5):
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    yh = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    conf = np.where(yh == 1, p, 1 - p)
    bins = np.minimum((conf * 10).astype(int), 9)
    ece = sum(abs((yh[bins == b] == y[bins == b]).mean() - conf[bins == b].mean()) * (bins == b).mean()
              for b in range(10) if (bins == b).any())
    two = len(set(y)) > 1
    return dict(accuracy=accuracy_score(y, yh), balanced_accuracy=balanced_accuracy_score(y, yh),
                precision=precision_score(y, yh, zero_division=0), sensitivity=recall_score(y, yh, zero_division=0),
                specificity=tn / (tn + fp) if tn + fp else float("nan"), f1=f1_score(y, yh, zero_division=0),
                auc=roc_auc_score(y, p) if two else float("nan"), mcc=matthews_corrcoef(y, yh),
                kappa=cohen_kappa_score(y, yh), brier=brier_score_loss(y, p), ece=float(ece),
                tp=int(tp), tn=int(tn), fp=int(fp), fn=int(fn))


@torch.no_grad()
def predict(model, loader, tta=False, force_gate=None):
    model.eval(); model.set_force_gate(force_gate)
    P, Y, G, losses = [], [], [], []
    for x, y, _ in loader:
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE)
        with torch.autocast(device_type=AMP_DEV, dtype=torch.float16, enabled=USE_AMP):
            lo, aux = model(x, return_aux=True)
            pr = lo.float().softmax(1)
            if tta:
                pr = (pr + model(torch.flip(x, dims=[3])).float().softmax(1)) / 2
        losses.append(F.nll_loss(pr.clamp_min(1e-7).log(), y, reduction="sum").item())
        P.append(pr[:, 1].cpu()); Y.append(y.cpu())
        G.append(torch.stack([g.float().mean((1, 2)) for g in aux["gates"]], 1).cpu())
    model.set_force_gate(None)
    P, Y, G = torch.cat(P).numpy(), torch.cat(Y).numpy(), torch.cat(G).numpy()
    return dict(prob=P, y=Y, loss=sum(losses) / len(Y), gate=G)

# %% [markdown]
# ## 6. Training with checkpoints (resumable) — one run = (fold, seed)
# * `checkpoints/fold{f}_seed{s}/last.pt` — saved every epoch: model, optimiser, scheduler, AMP scaler, RNG, history.
# * `best.pt` — best inner-validation AUC (fp16 weights). `result.json` — written when the run is complete.
# If Colab disconnects, just **Run all** again: finished runs are skipped and the current run resumes from its last epoch.

# %%
def seed_everything(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.benchmark = True


def atomic_save(obj, path):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp); os.replace(tmp, path)


def make_scaler():
    try:
        return torch.amp.GradScaler("cuda", enabled=USE_AMP)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=USE_AMP)


def param_groups(model):
    bb = list(model.backbone.parameters())
    qn = [p for n, p in model.named_parameters() if ".circuits." in n or "log_tau" in n]
    ids = {id(p) for p in bb + qn}
    rest = [p for p in model.parameters() if id(p) not in ids]
    return [dict(params=bb, lr=LR_BACKBONE, weight_decay=WEIGHT_DECAY),
            dict(params=rest, lr=LR_HEAD, weight_decay=WEIGHT_DECAY),
            dict(params=qn, lr=LR_QUANTUM, weight_decay=0.0)]


def run_one(fold, seed):
    rdir = CKPT_DIR / f"fold{fold}_seed{seed}"
    rdir.mkdir(parents=True, exist_ok=True)
    if (rdir / "result.json").exists():
        print(f"[fold {fold} seed {seed}] already finished -> skipped")
        return json.load(open(rdir / "result.json"))

    seed_everything(1000 * seed + fold)
    train_df, val_df, test_df = fold_split(fold)
    gen = torch.Generator()
    train_loader = make_loader(train_df, True, gen)
    val_loader, test_loader = make_loader(val_df, False), make_loader(test_df, False)

    model = QFANet().to(DEVICE)
    opt = torch.optim.AdamW(param_groups(model))
    steps_per_epoch = len(train_loader)
    total, warm = EPOCHS * steps_per_epoch, WARMUP_EPOCHS * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = make_scaler()
    crit = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    start, best, bad, hist = 0, dict(auc=-1.0, loss=float("inf"), epoch=-1), 0, []

    if (rdir / "last.pt").exists():
        ck = torch.load(rdir / "last.pt", map_location=DEVICE, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start, best, bad, hist = ck["epoch"] + 1, ck["best"], ck["bad"], ck["hist"]
        random.setstate(ck["rng_py"]); np.random.set_state(ck["rng_np"]); torch.set_rng_state(ck["rng_torch"])
        if DEVICE.type == "cuda" and ck.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all(ck["rng_cuda"])
        print(f"[fold {fold} seed {seed}] resumed from epoch {start}")

    print(f"[fold {fold} seed {seed}] train {len(train_df)} ({(~train_df.aug).sum()} originals) | "
          f"val {len(val_df)} | test {len(test_df)}")
    for ep in range(start, EPOCHS):
        if bad >= PATIENCE:
            break
        t0 = time.time()
        model.train(); gen.manual_seed(10_000 * seed + 100 * fold + ep)
        tl, tc, tn = 0.0, 0, 0
        for x, y, _ in train_loader:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            with torch.autocast(device_type=AMP_DEV, dtype=torch.float16, enabled=USE_AMP):
                lo = model(x)
                loss = crit(lo.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item() * len(y); tc += (lo.argmax(1) == y).sum().item(); tn += len(y)
        v = predict(model, val_loader)
        vm = compute_metrics(v["y"], v["prob"])
        rec = dict(epoch=ep, train_loss=tl / tn, train_acc=tc / tn, val_loss=v["loss"], val_auc=vm["auc"],
                   val_acc=vm["accuracy"], gate=float(v["gate"].mean()), sec=time.time() - t0)
        hist.append(rec)
        vauc = -1.0 if math.isnan(vm["auc"]) else vm["auc"]
        if vauc > best["auc"] + 1e-4 or (abs(vauc - best["auc"]) <= 1e-4 and v["loss"] < best["loss"]):
            best, bad = dict(auc=vauc, loss=v["loss"], epoch=ep), 0
            atomic_save({k: (t.half() if t.is_floating_point() else t) for k, t in model.state_dict().items()},
                        rdir / "best.pt")
        else:
            bad += 1
        atomic_save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                         scaler=scaler.state_dict(), epoch=ep, best=best, bad=bad, hist=hist,
                         rng_py=random.getstate(), rng_np=np.random.get_state(), rng_torch=torch.get_rng_state(),
                         rng_cuda=torch.cuda.get_rng_state_all() if DEVICE.type == "cuda" else None),
                    rdir / "last.pt")
        print(f"  ep {ep:02d} | train loss {rec['train_loss']:.3f} acc {rec['train_acc']:.3f} | val loss "
              f"{rec['val_loss']:.3f} auc {rec['val_auc']:.3f} | gate(q) {rec['gate']:.2f} | {rec['sec']:.0f}s"
              + ("  *best" if best["epoch"] == ep else ""))

    # ---- test once with the best checkpoint ----
    sd = torch.load(rdir / "best.pt", map_location=DEVICE, weights_only=False)
    model.load_state_dict({k: t.float() if t.is_floating_point() else t for k, t in sd.items()})
    full = predict(model, test_loader, tta=TTA)
    q_off = predict(model, test_loader, tta=TTA, force_gate=0.0)
    c_off = predict(model, test_loader, tta=TTA, force_gate=1.0)
    taus = [float(b.qfa.log_tau.clamp(math.log(0.01), 0).exp().mean()) for b in model.blocks]
    res = dict(fold=fold, seed=seed, best_epoch=best["epoch"], best_val_auc=best["auc"], history=hist,
               test=compute_metrics(full["y"], full["prob"]),
               test_quantum_off=compute_metrics(q_off["y"], q_off["prob"]),
               test_classical_off=compute_metrics(c_off["y"], c_off["prob"]),
               gate_mean=float(full["gate"].mean()), gate_std=float(full["gate"].std()), tau=taus,
               names=list(test_df.name), patients=list(test_df.patient), y=full["y"].tolist(),
               prob=full["prob"].tolist(), gate_per_image=full["gate"][:, -1].tolist())
    json.dump(res, open(rdir / "result.json", "w"))
    if not KEEP_LAST_CKPT and (rdir / "last.pt").exists():
        (rdir / "last.pt").unlink()
    t = res["test"]
    print(f"[fold {fold} seed {seed}] TEST acc {t['accuracy']:.3f} | F1 {t['f1']:.3f} | AUC {t['auc']:.3f} | "
          f"MCC {t['mcc']:.3f} | quantum gate {res['gate_mean']:.2f}")
    del model, opt; torch.cuda.empty_cache() if DEVICE.type == "cuda" else None
    return res

# %% [markdown]
# ## 7. Run 5 folds × 5 seeds (25 runs)
# Expected time on a T4: about 2–4 min per run → roughly 1–1.5 h in total. Safe to interrupt and re-run.

# %%
T_START = time.time()
ALL = []
for fold in RUN_FOLDS:
    for seed in SEEDS:
        ALL.append(run_one(fold, seed))
        print(f"--- {len(ALL)}/{len(RUN_FOLDS) * len(SEEDS)} runs done, {(time.time() - T_START) / 60:.1f} min elapsed ---")

# %% [markdown]
# ## 8. Results: mean ± std, 95 % CI, seed ensemble, quantum-branch evidence

# %%
MAIN = ["accuracy", "balanced_accuracy", "precision", "sensitivity", "specificity", "f1", "auc", "mcc", "kappa",
        "brier", "ece"]
runs = pd.DataFrame([dict(fold=r["fold"], seed=r["seed"], best_epoch=r["best_epoch"], gate=r["gate_mean"],
                          **{m: r["test"][m] for m in MAIN}) for r in ALL])
runs.to_csv(RES_DIR / "per_run_metrics.csv", index=False)


def ci95(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 2:
        return (float("nan"), float("nan"))
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x))
    return (x.mean() - h, x.mean() + h)


summary = pd.DataFrame({m: dict(mean=runs[m].mean(), std=runs[m].std(ddof=1), ci_low=ci95(runs[m])[0],
                                ci_high=ci95(runs[m])[1]) for m in MAIN}).T
summary.to_csv(RES_DIR / "summary_25runs.csv")
print(f"=== QFA-Net, {len(runs)} runs ({len(RUN_FOLDS)} folds x {len(SEEDS)} seeds), test = unseen patients ===")
print(summary.round(4).to_string())
print("\nper-fold mean (over seeds):\n", runs.groupby("fold")[["accuracy", "f1", "auc", "mcc"]].mean().round(4))
print("\nper-seed mean (over folds):\n", runs.groupby("seed")[["accuracy", "f1", "auc", "mcc"]].mean().round(4))
with open(RES_DIR / "summary_table.tex", "w") as fh:
    fh.write(" & ".join(MAIN) + r" \\" + "\n")
    fh.write(" & ".join(f"{summary.loc[m, 'mean']:.3f} $\\pm$ {summary.loc[m, 'std']:.3f}" for m in MAIN) + r" \\" + "\n")

# ---- 5-seed ensemble on out-of-fold predictions + patient-cluster bootstrap ----
oof = pd.concat([pd.DataFrame(dict(name=r["names"], patient=r["patients"], y=r["y"], prob=r["prob"],
                                   fold=r["fold"], seed=r["seed"])) for r in ALL])
ens = oof.groupby(["name", "patient", "fold"], as_index=False).agg(y=("y", "first"), prob=("prob", "mean"))
ens.to_csv(RES_DIR / "oof_seed_ensemble.csv", index=False)
ens_m = compute_metrics(ens.y, ens.prob)


def cluster_bootstrap(df, B=2000, rs=0):
    rng = np.random.default_rng(rs)
    idx = df.groupby("patient").indices
    pats = np.array(list(idx))
    out = {m: [] for m in ["accuracy", "f1", "auc", "mcc"]}
    for _ in range(B):
        rows_ = np.concatenate([idx[p] for p in rng.choice(pats, len(pats))])
        d = df.iloc[rows_]
        if d.y.nunique() < 2:
            continue
        mm = compute_metrics(d.y, d.prob)
        for m in out:
            out[m].append(mm[m])
    return {m: (np.percentile(v, 2.5), np.percentile(v, 97.5)) for m, v in out.items()}


boot = cluster_bootstrap(ens)
print(f"\n=== 5-seed ensemble, all {len(ens)} original photos (each tested once, by a model that never saw the patient) ===")
for m in ["accuracy", "f1", "auc", "mcc"]:
    print(f"  {m:10s} {ens_m[m]:.4f}   95% patient-bootstrap CI [{boot[m][0]:.4f}, {boot[m][1]:.4f}]")

# ---- quantum-branch evidence (inference-time knock-out, paired over 25 runs) ----
ko = pd.DataFrame([dict(fold=r["fold"], seed=r["seed"], full=r["test"]["auc"], quantum_off=r["test_quantum_off"]["auc"],
                        classical_off=r["test_classical_off"]["auc"], full_acc=r["test"]["accuracy"],
                        quantum_off_acc=r["test_quantum_off"]["accuracy"], gate=r["gate_mean"], tau=np.mean(r["tau"]))
                   for r in ALL])
ko.to_csv(RES_DIR / "quantum_knockout.csv", index=False)
print("\n=== Quantum-branch knock-out (same trained weights, branch switched off at test time) ===")
print(ko[["full", "quantum_off", "classical_off", "full_acc", "quantum_off_acc", "gate", "tau"]].describe()
      .loc[["mean", "std"]].round(4).to_string())
try:
    w = stats.wilcoxon(ko.full, ko.quantum_off)
    print(f"Wilcoxon signed-rank (AUC full vs quantum-off), n={len(ko)}: statistic={w.statistic:.1f}, p={w.pvalue:.4g}")
except ValueError as e:
    print("Wilcoxon not computable:", e)

FINAL = dict(n_runs=len(runs), summary={m: summary.loc[m].to_dict() for m in MAIN}, seed_ensemble=ens_m,
             seed_ensemble_bootstrap_ci=boot, knockout_mean=ko.mean(numeric_only=True).to_dict(),
             quantum_selftests=QTESTS)
json.dump(FINAL, open(RES_DIR / "final_results.json", "w"), indent=2, default=float)

# %%
# ---- figures ----
fig, ax = plt.subplots(1, 4, figsize=(22, 4.6))
for f in sorted(ens.fold.unique()):
    d = ens[ens.fold == f]
    if d.y.nunique() > 1:
        fpr, tpr, _ = roc_curve(d.y, d.prob)
        ax[0].plot(fpr, tpr, label=f"fold {f} (AUC {roc_auc_score(d.y, d.prob):.3f})")
fpr, tpr, _ = roc_curve(ens.y, ens.prob)
ax[0].plot(fpr, tpr, "k", lw=2.5, label=f"pooled (AUC {ens_m['auc']:.3f})")
ax[0].plot([0, 1], [0, 1], ":", c="gray"); ax[0].set(title="ROC, 5-seed ensemble", xlabel="FPR", ylabel="TPR")
ax[0].legend(fontsize=8)
cm = confusion_matrix(ens.y, (ens.prob >= 0.5).astype(int))
ax[1].imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        ax[1].text(j, i, cm[i, j], ha="center", va="center", fontsize=14)
ax[1].set(xticks=[0, 1], yticks=[0, 1], xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, xlabel="predicted",
          ylabel="true", title="Confusion matrix (ensemble, all photos)")
bp_ = [runs[m].dropna() for m in ["accuracy", "balanced_accuracy", "f1", "auc", "mcc"]]
try:
    ax[2].boxplot(bp_, tick_labels=["acc", "bal.acc", "F1", "AUC", "MCC"])
except TypeError:
    ax[2].boxplot(bp_, labels=["acc", "bal.acc", "F1", "AUC", "MCC"])
ax[2].set_title(f"Spread over {len(runs)} runs (5 folds x 5 seeds)")
ax[3].bar(["full", "quantum off", "classical off"], [ko.full.mean(), ko.quantum_off.mean(), ko.classical_off.mean()],
          yerr=[ko.full.std(), ko.quantum_off.std(), ko.classical_off.std()], color=["C2", "C0", "C3"], capsize=6)
ax[3].set(ylim=(0, 1), title="Test AUC: branch knock-out", ylabel="AUC")
plt.tight_layout(); plt.savefig(FIG_DIR / "results_overview.png", dpi=200); plt.show()

fig, ax = plt.subplots(1, 3, figsize=(17, 4))
for r in ALL:
    if r["seed"] == SEEDS[0]:
        h = pd.DataFrame(r["history"])
        ax[0].plot(h.epoch, h.train_loss, label=f"fold {r['fold']}"); ax[1].plot(h.epoch, h.val_auc)
        ax[2].plot(h.epoch, h.gate)
ax[0].set(title="train loss (seed 0)", xlabel="epoch"); ax[0].legend(fontsize=8)
ax[1].set(title="inner-val AUC (seed 0)", xlabel="epoch"); ax[2].set(title="mean quantum gate g", xlabel="epoch")
plt.tight_layout(); plt.savefig(FIG_DIR / "training_curves.png", dpi=200); plt.show()

# %% [markdown]
# ## 9. Explainability: 5 XAI methods + quantum-attention map, with faithfulness scores
# For each fold, the seed-`XAI_SEED` model explains up to `XAI_N_PER_FOLD` **test** photos (unseen patients).
# * **Grad-CAM / Grad-CAM++** on the last ConvNeXt stage · **Integrated Gradients** (32 steps) · **SmoothGrad** (25 samples)
#   · **Occlusion** (32-px patch, stride 16) · **QFA map** = [CLS]→patch row of the quantum fidelity attention.
# * **Faithfulness:** deletion AUC (remove most-salient pixels first; lower = better) and insertion AUC (add them to a
#   blurred image; higher = better), compared with a **random** saliency map. Wilcoxon test vs random.

# %%
def _norm(m):
    m = m - m.min()
    return m / (m.max() + 1e-8)


def _up(m):
    return F.interpolate(m[None, None], size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)[0, 0]


def xai_gradcams(model, x, t):
    model.keep_feat = True; model.zero_grad()
    model(x)[0, t].backward()
    A, G = model.feat.detach()[0], model.feat.grad.detach()[0]
    model.keep_feat, model.feat = False, None
    cam = F.relu((G.mean((1, 2), keepdim=True) * A).sum(0))
    g2, g3 = G ** 2, G ** 3
    den = 2 * g2 + (A * g3).sum((1, 2), keepdim=True)
    alpha = g2 / torch.where(den != 0, den, torch.ones_like(den))
    campp = F.relu(((alpha * F.relu(G)).sum((1, 2), keepdim=True) * A).sum(0))
    return _norm(_up(cam)), _norm(_up(campp))


def xai_ig(model, x, t, steps=32, chunk=8):
    base = torch.zeros_like(x)
    total = torch.zeros_like(x)
    alphas = torch.linspace(1 / steps, 1, steps, device=x.device)
    for i in range(0, steps, chunk):
        a = alphas[i:i + chunk].view(-1, 1, 1, 1)
        xs = (base + a * (x - base)).requires_grad_(True)
        g, = torch.autograd.grad(model(xs)[:, t].sum(), xs)
        total += g.sum(0, keepdim=True)
    return _norm(((total / steps) * (x - base)).abs().sum(1)[0])


def xai_smoothgrad(model, x, t, n=25, sigma=0.15, chunk=8):
    s = sigma * (x.max() - x.min())
    acc = torch.zeros_like(x[0])
    for i in range(0, n, chunk):
        k = min(chunk, n - i)
        xs = (x.repeat(k, 1, 1, 1) + s * torch.randn(k, *x.shape[1:], device=x.device)).requires_grad_(True)
        g, = torch.autograd.grad(model(xs)[:, t].sum(), xs)
        acc += g.abs().sum(0)
    return _norm(acc.sum(0))


@torch.no_grad()
def xai_occlusion(model, x, t, patch=32, stride=16, chunk=32):
    p0 = model(x).softmax(1)[0, t]
    pos = [(i, j) for i in range(0, IMG_SIZE - patch + 1, stride) for j in range(0, IMG_SIZE - patch + 1, stride)]
    heat, cnt = torch.zeros(IMG_SIZE, IMG_SIZE, device=x.device), torch.zeros(IMG_SIZE, IMG_SIZE, device=x.device)
    for k in range(0, len(pos), chunk):
        batch = x.repeat(len(pos[k:k + chunk]), 1, 1, 1).clone()
        for b, (i, j) in enumerate(pos[k:k + chunk]):
            batch[b, :, i:i + patch, j:j + patch] = 0
        drop = p0 - model(batch).softmax(1)[:, t]
        for b, (i, j) in enumerate(pos[k:k + chunk]):
            heat[i:i + patch, j:j + patch] += drop[b]; cnt[i:i + patch, j:j + patch] += 1
    return _norm(F.relu(heat / cnt.clamp_min(1)))


@torch.no_grad()
def xai_qfa(model, x):
    _, aux = model(x, return_aux=True)
    A = aux["qmaps"][-1][0].mean(0)[0, 1:]          # [CLS] row, mean over quantum heads
    g = IMG_SIZE // 32
    return _norm(_up(A.view(g, g).float()))


_trapz = getattr(np, "trapezoid", None) or np.trapz


def _boxplot(ax, data, labels):
    try:
        return ax.boxplot(data, tick_labels=labels)
    except TypeError:
        return ax.boxplot(data, labels=labels)


@torch.no_grad()
def deletion_insertion(model, x, sal, t, steps=20):
    order = sal.flatten().argsort(descending=True)
    n = order.numel()
    blur = T.functional.gaussian_blur(x, kernel_size=31, sigma=10.0)
    dels, ins = [], []
    for k in range(steps + 1):
        m = torch.zeros(n, device=x.device); m[order[: k * n // steps]] = 1
        m = m.view(1, 1, IMG_SIZE, IMG_SIZE)
        dels.append(x * (1 - m)); ins.append(blur * (1 - m) + x * m)
    pd_ = model(torch.cat(dels)).softmax(1)[:, t].cpu().numpy()
    pi_ = model(torch.cat(ins)).softmax(1)[:, t].cpu().numpy()
    return _trapz(pd_, dx=1 / steps), _trapz(pi_, dx=1 / steps)


METHODS = ["Grad-CAM", "Grad-CAM++", "Integrated Gradients", "SmoothGrad", "Occlusion", "QFA map (quantum)"]
xai_rows, examples = [], []
torch.manual_seed(0)
for fold in RUN_FOLDS:
    bp = CKPT_DIR / f"fold{fold}_seed{XAI_SEED}" / "best.pt"
    if not bp.exists():
        continue
    model = QFANet(pretrained=False).to(DEVICE)
    model.load_state_dict({k: t.float() if t.is_floating_point() else t
                           for k, t in torch.load(bp, map_location=DEVICE, weights_only=False).items()})
    model.eval()
    _, _, test_df = fold_split(fold)
    test_df = test_df.sample(min(XAI_N_PER_FOLD, len(test_df)), random_state=fold)
    for _, r in test_df.iterrows():
        x = TF_EVAL(Image.fromarray(CACHE[r.path]))[None].to(DEVICE)
        with torch.no_grad():
            pr = model(x).softmax(1)[0]
        t = int(pr.argmax())
        gc, gcpp = xai_gradcams(model, x, t)
        maps = {"Grad-CAM": gc, "Grad-CAM++": gcpp, "Integrated Gradients": xai_ig(model, x, t),
                "SmoothGrad": xai_smoothgrad(model, x, t), "Occlusion": xai_occlusion(model, x, t),
                "QFA map (quantum)": xai_qfa(model, x), "Random": torch.rand(IMG_SIZE, IMG_SIZE, device=DEVICE)}
        for mname, sal in maps.items():
            d_auc, i_auc = deletion_insertion(model, x, sal, t)
            xai_rows.append(dict(fold=fold, name=r["name"], y=r.label, pred=t, prob=float(pr[t]), method=mname,
                                 deletion_auc=d_auc, insertion_auc=i_auc))
        if len(examples) < 8 and (len(examples) < 4 or t == r.label):
            examples.append((r, t, float(pr[t]), {k: v.cpu().numpy() for k, v in maps.items() if k != "Random"}))
    del model

xai = pd.DataFrame(xai_rows)
xai.to_csv(RES_DIR / "xai_faithfulness_per_image.csv", index=False)
xs = xai.groupby("method")[["deletion_auc", "insertion_auc"]].agg(["mean", "std"]).round(4)
print("=== XAI faithfulness (deletion: lower is better, insertion: higher is better) ===")
print(xs.to_string())
rand = xai[xai.method == "Random"].set_index(["fold", "name"])
sig = []
for mname in METHODS:
    d = xai[xai.method == mname].set_index(["fold", "name"])
    try:
        pdl = stats.wilcoxon(d.deletion_auc, rand.loc[d.index].deletion_auc).pvalue
        pin = stats.wilcoxon(d.insertion_auc, rand.loc[d.index].insertion_auc).pvalue
    except ValueError:
        pdl = pin = float("nan")
    sig.append(dict(method=mname, deletion_p_vs_random=pdl, insertion_p_vs_random=pin))
sig = pd.DataFrame(sig); print(sig.to_string(index=False))
xs.to_csv(RES_DIR / "xai_faithfulness_summary.csv"); sig.to_csv(RES_DIR / "xai_vs_random_wilcoxon.csv", index=False)

# example grid
if examples:
    fig, axes = plt.subplots(len(examples), 1 + len(METHODS), figsize=(2.6 * (1 + len(METHODS)), 2.7 * len(examples)))
    axes = np.atleast_2d(axes)
    for i, (r, t, p, maps) in enumerate(examples):
        img = CACHE[r.path]
        axes[i, 0].imshow(img); axes[i, 0].set_title(f"{r['name']}\ntrue {CLASS_NAMES[r.label]} | pred "
                                                     f"{CLASS_NAMES[t]} {p:.2f}", fontsize=8)
        for j, mname in enumerate(METHODS):
            axes[i, j + 1].imshow(img); axes[i, j + 1].imshow(maps[mname], cmap="jet", alpha=0.45)
            if i == 0:
                axes[i, j + 1].set_title(mname, fontsize=9)
    for a in axes.ravel():
        a.axis("off")
    plt.tight_layout(); plt.savefig(FIG_DIR / "xai_examples.png", dpi=170); plt.show()

fig, ax = plt.subplots(1, 2, figsize=(13, 4))
order = METHODS + ["Random"]
for k, col in enumerate(["deletion_auc", "insertion_auc"]):
    _boxplot(ax[k], [xai[xai.method == m][col] for m in order], [m.replace(" ", "\n") for m in order])
    ax[k].set_title(col.replace("_", " ") + (" (lower = better)" if k == 0 else " (higher = better)"))
    ax[k].tick_params(axis="x", labelsize=7)
plt.tight_layout(); plt.savefig(FIG_DIR / "xai_faithfulness.png", dpi=200); plt.show()

# %% [markdown]
# ## 10. Output files (in `MyDrive/QAttn_Hybrid_Monkeypox/`)
# | file | content |
# |---|---|
# | `results/summary_25runs.csv`, `summary_table.tex` | mean, std, 95 % CI of every metric over 25 runs |
# | `results/per_run_metrics.csv` | each fold × seed run |
# | `results/oof_seed_ensemble.csv`, `final_results.json` | ensemble predictions, bootstrap CIs, everything in one JSON |
# | `results/quantum_knockout.csv`, `quantum_selftests.json` | quantum-branch evidence, simulator verification |
# | `results/xai_*.csv` | XAI faithfulness per image, summary, tests vs random |
# | `figures/*.png` | ROC, confusion matrix, run spread, knock-out, training curves, XAI grid, faithfulness |
# | `checkpoints/fold*_seed*/best.pt, result.json` | best weights and full result of every run |

# %%
print("finished. total time this session: %.1f min" % ((time.time() - T_START) / 60))
print("all outputs in", PROJECT_DIR)
