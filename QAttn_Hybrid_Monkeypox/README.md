# QFA-Net: Hybrid Quantum Fidelity Attention for Monkeypox skin lesions

## Files
- `QFA_Net_Monkeypox_Colab.ipynb`: the notebook to upload to Google Colab.
- `qfa_net_monkeypox.py`: the same code as a plain script. The notebook is generated from it.

## How to run (Colab, T4)
1. Go to colab.research.google.com, then File → Upload notebook, and pick `QFA_Net_Monkeypox_Colab.ipynb`.
2. Runtime → Change runtime type → **T4 GPU**.
3. Runtime → **Run all**. Allow Google Drive access when Colab asks.

You do not need to upload the dataset. The notebook downloads the public Kaggle *Monkeypox Skin Lesion Dataset* (`nafin59/monkeypox-skin-lesion-dataset`) through `kagglehub`, with no login. If you put `monkeypox-skin-lesion-dataset.zip` in the top folder of your Drive, the notebook uses that copy instead.

The full run takes about 1 to 1.5 h on a T4: 5 folds × 5 seeds = 25 runs, then the XAI step. If Colab disconnects, press **Run all** again. Finished runs are skipped, and the unfinished run continues from its last saved epoch.

## Outputs (`MyDrive/QAttn_Hybrid_Monkeypox/`)
- `results/`: per-run metrics, the 25-run summary (mean, std, 95% CI), a LaTeX table, seed-ensemble results with bootstrap CIs, quantum knock-out tests, simulator self-tests and XAI faithfulness scores.
- `figures/`: ROC curves, confusion matrix, spread across runs, knock-out results, training curves, XAI example grid and faithfulness box plots.
- `checkpoints/fold*_seed*/`: `best.pt` (fp16 weights, about 60 MB each), `result.json`, and `last.pt` while a run is still in progress.

## The model
- **Backbone:** ConvNeXt-Tiny (ImageNet-pretrained) → 49 patch tokens + [CLS].
- **Hybrid block:** classical multi-head self-attention and **Quantum Fidelity Self-Attention** run in parallel, then a learned per-token gate mixes the two.
  - The quantum branch uses 2 heads × 6 qubits, with a 3-layer data re-uploading circuit.
  - Attention score = |⟨ψ(q)|ψ(k)⟩|². The values are Pauli ⟨Z⟩ and ⟨ZZ⟩ measured on the key state.
- **Simulator:** exact state-vector simulation in PyTorch on the GPU. It is checked against analytic results, the parameter-shift rule and PennyLane.

## Evaluation protocol
- Patient-grouped 5-fold CV. Test sets contain only original photos of unseen patients.
- Inner validation split by patient, used for early stopping.
- Augmentation: offline augmented copies (training patients only), online transforms, and test-time flip averaging (TTA).
- Five XAI methods: Grad-CAM, Grad-CAM++, Integrated Gradients, SmoothGrad and Occlusion. The notebook also shows the model's own quantum-attention map. Each method gets a deletion/insertion faithfulness score, compared with a random-saliency baseline.

## Scope
- The circuits are simulated without noise, so the results make no claim of quantum advantage.
- As requested, only the proposed model is trained. Setting `BRANCH_MODE = "classical"` retrains a classical-only ablation if a reviewer asks for one.

## Verification status (11 Dec 2026)
- Quantum simulator: passed the analytic, unitarity and parameter-shift tests. It matches PennyLane 0.31 to 1.4e-7 (`_local/pennylane_crosscheck.txt`).
- Data pipeline: checked locally. 228 originals from 162 patients, 3,192 augmented copies, 5 patient-disjoint folds. The model forward pass also runs.
- **The full 25-run training has not been run yet.** The local Mac (M1, 8 GB) ran out of memory with ConvNeXt-Tiny. Run it on the Colab T4.
- Local run with less memory: `QFA_BACKBONE=efficientnet_b0 QFA_BATCH=16 QFA_DATA=../monkeypox-skin-lesion-dataset PYTHONPATH=_local/pylib /opt/anaconda3/bin/python3 qfa_net_monkeypox.py`
