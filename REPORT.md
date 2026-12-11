# Monkeypox × Quantum Neural Network: full report

Four Kaggle monkeypox datasets → preprocessing → the same **Quantum Neural Network (QNN)** built in PennyLane → results.
Every QNN is compared with two classical models trained on **exactly the same features**, so the comparison is fair.

---

## 1. Results at a glance

| # | Dataset | Task | Qubits | QNN accuracy | Logistic Reg. | MLP (classical NN) | Always guess majority |
|---|---|---|---|---|---|---|---|
| 1 | Monkeypox Dataset (case timeline) | Hospitalised? Y/N | 6 | **0.817** (AUC 0.89) | 0.780 | 0.793 | 0.610 |
| 2 | Countrywise daily cases | Next week rising or falling? | 4 | **0.617** (AUC 0.75) | 0.518 | 0.667 | 0.333 |
| 3 | Skin lesion images | Monkeypox vs Others | 8 | **0.632 ± 0.088** (AUC 0.65) | 0.623 | 0.623 | 0.553 |
| 4 | Monkeypox tweets | VADER sentiment (neg/neu/pos) | 6 | **0.578** (AUC 0.76) | 0.584 | 0.587 | 0.333 |

All four QNNs beat the "always guess the majority class" baseline. The QNN is **roughly equal** to small classical models. It is slightly ahead on datasets 1 and 3, and slightly behind on dataset 4. On dataset 2 it lands between the two classical models.
**This is not a quantum advantage.** It shows that a 38 to 74 parameter quantum circuit can learn these tasks about as well as small classical models. (See §6.)

Files: per-dataset metrics in `results/*.json`, training curves and confusion matrices in `results/*.png`, full console output in `results/logs/*.log`.

---

## 2. The QNN (shared by all four datasets): `common/qnn.py`

```
features (scaled to [0, π]) ──► AngleEmbedding (RY) ──► StronglyEntanglingLayers ×3 ──► ⟨Z⟩ on qubit 0 (binary)
         one feature per qubit                         trainable rotations + CNOTs      or qubits 0,1,2 (3 classes)
                                                                                          └─► scale·⟨Z⟩ + bias ─► sigmoid / softmax
```

| Part | What was used | Why | Alternatives (and why not) |
|---|---|---|---|
| Simulator | `default.qubit` (exact state-vector) | Exact results, no noise. Supports backprop and batching, which makes it fast for 4 to 8 qubits | `lightning.qubit` is faster for more than 15 qubits, but at 4 to 8 qubits it would gain nothing. Real IBM/IonQ hardware: queues, shot noise, and thousands of circuit runs per epoch. Not practical for training here. |
| Encoding | **Angle encoding** (each feature becomes an RY rotation angle) | Simple and shallow. One qubit per feature makes the circuit easy to read | *Amplitude encoding* packs 2ⁿ features into n qubits, but needs deep state-preparation circuits and normalisation. *IQP / ZZ feature maps* are more expressive but deeper and slower to train. *Data re-uploading* is a good next step (see §7). |
| Trainable part | `StronglyEntanglingLayers`, 3 layers | Standard, well-studied ansatz. Every qubit gets general rotations, and CNOT rings spread information across all qubits | `BasicEntanglerLayers` (fewer parameters, less expressive). Hardware-efficient ansatz (similar). QCNN (designed for image-like data, more complex). |
| Depth | 3 layers | Enough expressivity for 4 to 8 features. Deeper random circuits risk **barren plateaus**, where gradients vanish | More layers were not needed: training accuracy was already near the test ceiling |
| Readout | ⟨Z⟩ expectation × trainable scale + bias | ⟨Z⟩ lies in [−1, 1], and the scale lets it act as a confident logit | Measuring shot-based bitstrings (noisier). A parity readout. |
| Loss / optimiser | Cross-entropy, Adam (lr 0.05), mini-batches of 16–32 | Standard for classification. Adam copes well with the oscillating loss surfaces of quantum circuits | Gradient descent (slower). SPSA (needed on real hardware, noisier). Quantum natural gradient (expensive). |
| Gradients | Backpropagation through the simulator | Exact and fast in simulation | Parameter-shift rule: needed on real hardware, but costs 2 circuit runs per parameter |

**Why reduce every dataset to 4–8 numbers?** A simulated quantum computer's memory doubles with each qubit (2ⁿ amplitudes). More importantly, today's real devices are small and noisy. So each dataset is compressed, using PCA, SVD, or LDA, down to as many features as qubits. Every scaler and every PCA is **fit on training data only**, so no test information leaks into training.

**Classical comparison models** (same features as the QNN): Logistic Regression (the simplest model) and an MLP with one hidden layer of 16 units (a small classical neural network). Parameter counts: QNN 38–74, LR 5–21, MLP 97–163.

---

## 3. Per-dataset details

### Dataset 1: Monkeypox Dataset (deepcontractor), `01_case_timeline_qnn.py`
**Data:** `Worldwide_Case_Detection_Timeline.csv` has 65,546 case rows, but almost all fields are empty. Only **328 rows** have a Hospitalised label (199 N, 129 Y).
The other two files in this dataset are country totals: about 100 rows and no useful label. They are loaded and summarised, but no model is trained on them.

**Preprocessing**
1. Keep only rows with a Y/N label. Missing labels cannot be used to train.
2. Age: ranges like "20-44" become the midpoint (32). Missing ages are filled with the median, plus an `age_missing` flag. Being missing is itself information.
3. Gender: lower-cased and stripped ("Male", "male " → male), plus a missing flag.
4. Symptoms (free text): keyword flags for fever, skin (rash, lesion, blister…), systemic (headache, fatigue…), severe (encephalitis, sepsis…), and a count of symptoms.
5. Isolated / travel history: binary flags. Date: days since 1 Jan 2022.
6. Country: one-hot columns for the 8 most frequent countries.
7. That gives 22 features. They are standardised, reduced by PCA to 6 (keeping 63% of the variance), then scaled to [0, π].
8. Stratified 75/25 split: 246 train, 82 test.

**Results:** QNN 81.7% accuracy, F1 0.807, AUC 0.892. That beats LR (78.0%) and the MLP (79.3%). The QNN caught 75% of hospitalised patients; LR caught 53%.

**Important caveat:** the label mostly reflects each **country's reporting habits**. Hungary, Luxembourg and Portugal reported 0 of 121 cases as hospitalised; Germany reported 18 of 23 and Singapore 8 of 8. So the models are learning "which country reported this", not medical risk. With only 82 test rows, a 3–4 point gap between models is 2–3 patients: not statistically meaningful.

### Dataset 2: Countrywise daily cases (aravindas01), `02_countrywise_trend_qnn.py`
**Data:** 141 irregular report dates (31 Jan–22 Sep 2022) × 112 countries of new cases. It has no label.

**Preprocessing and label**
1. Spread the irregular dates onto a daily calendar (missing day = 0), then sum by week. Many countries reported only on certain weekdays, and weekly totals remove that noise.
2. Label created: **"Will next week's cases be higher than this week's?"** (1 = rising).
3. Features from the last 4 weeks: log(1+cases) for each week, 1-week growth, 4-week slope, cumulative cases so far, and this week's cases as a share of the peak so far. Logs are used because counts range from 1 to over 3,000.
4. Skip windows with fewer than 5 cases in total, and exact ties. That leaves 603 samples.
5. **Time-based split:** train on weeks up to 22 Aug (441 samples), test on later weeks (162). A random split would let the model "see the future".
6. PCA to 4 qubits (keeping 98% of the variance), then scaled to [0, π].

**Results:** QNN 61.7% (AUC 0.75) vs LR 51.8% and MLP 66.7%. The majority baseline is only 33%, because training was mostly "rising" weeks while the test period (late Aug–Sep) was mostly falling: the outbreak was ending. This shift between periods makes the task hard for every model. The QNN over-predicts "rising" (54 of 108 falling weeks were called rising).

### Dataset 3: Skin lesion images (nafin59), `03_skin_lesion_qnn.py`
**Data:** 228 original photos (102 Monkeypox, 126 Others such as chickenpox and measles) from 162 patients, plus 3,192 augmented copies.

**Preprocessing**
1. Each image becomes a 32×32 RGB thumbnail (3,072 numbers) plus 16-bin HSV colour histograms (48 numbers), for 3,120 features.
2. **Leakage guard:** file names encode the patient (`M01_02_05` is patient M01, photo 2, augmented copy 5). Splits are made **by patient**. Training uses train-patient originals plus up to 6 augmented copies each. Testing uses only **original** photos of **unseen** patients. Testing on augmented copies, or splitting at random, would inflate accuracy.
3. Standardise, then PCA to 8 qubits (keeping about 77% of the variance), then scale to [0, π]. All of this is fit inside each fold.
4. **5-fold patient-grouped cross-validation:** a single split would leave only about 48 test photos. Under CV, every original photo is tested once.

**Results (mean ± std over 5 folds):** QNN 63.2% ± 8.8 (F1 0.625) vs LR 62.3% and MLP 62.3%. The majority baseline is 55.3%.
This is the weakest dataset, and the reason is the **features**, not the QNN: compressing raw pixels into 8 numbers throws away the lesion texture and shape. See §7 for how to fix this with CNN features.

### Dataset 4: Monkeypox tweets (vencerlanz09), `04_tweets_sentiment_qnn.py`
**Data:** 95,246 tweets over 16 days (19 Aug–3 Sep 2022). There is **no sentiment label**.

**Preprocessing**
1. Keep English only (82,824 tweets). Decode HTML (`&amp;` → `&`), and remove URLs, @mentions and "RT".
2. Keep each hashtag's word but drop the `#`. Keep capitals, `!` and emojis, because **VADER uses them** ("GREAT!!!" scores more positive than "great").
3. Drop tweets with fewer than 3 words, and remove duplicates (retweets and spam). That leaves 69,034 tweets.
4. **VADER** labels every tweet: compound score ≤ −0.05 is negative, ≥ 0.05 is positive, anything else neutral (the thresholds recommended by VADER's authors). The result is 21,531 negative, 24,588 neutral, and 22,915 positive.
5. Balanced sample of 3,000 tweets per class, split 75/25: 6,750 train, 2,250 test.
6. Text to numbers: TF-IDF (5,000 words and word pairs, English stop-words removed), then SVD to 300 dimensions. Six qubit features are then built: **2 LDA axes** (the directions that best separate the 3 sentiments, fit on training data only) plus the top 4 SVD topics.
   *Why not plain PCA to 6?* I tried it first: it kept only about 10% of the text's variance and reached about 45% accuracy, because the largest-variance directions are **topics**, not sentiment.

**Results:** QNN 57.8% (F1 0.578, AUC 0.76), about the same as LR (58.4%) and the MLP (58.7%). The majority baseline is 33%.
For reference, logistic regression on the **full** 5,000-dimension TF-IDF reaches 69.9%. That 12-point gap is the price of squeezing text into 6 qubits.
**Caveat:** the models are learning to **imitate VADER**, not human judgement. VADER misreads sarcasm and context. For example, "Is it true about monkeypox?" is scored positive because of the word "true".

---

## 4. Why PennyLane?

| | PennyLane (used) | Qiskit (IBM) | TensorFlow Quantum | Cirq (Google) | torchquantum |
|---|---|---|---|---|---|
| Built for **QML** (training circuits like neural nets) | ✅ main purpose | ✅ via `qiskit-machine-learning` add-on | ✅ | ❌ circuits only | ✅ |
| Automatic gradients (backprop, parameter-shift) | ✅ built in | partial | ✅ | ❌ | ✅ |
| Ready-made QNN templates (AngleEmbedding, StronglyEntanglingLayers) | ✅ | some | some | ❌ | some |
| Works with NumPy, PyTorch, JAX, TensorFlow | ✅ any | own primitives | TensorFlow only | NumPy | PyTorch only |
| Runs on real hardware | ✅ via plugins (IBM, IonQ, Rigetti, Braket) | ✅ IBM | limited | ✅ Google | ❌ |
| Maintenance status (2026) | active | active | **unmaintained** (no recent TF support) | active | research |

**Short answer:** PennyLane was designed for exactly this job: treating a quantum circuit as a trainable layer and differentiating it automatically. It runs on the laptop with plain NumPy (no PyTorch or TensorFlow install needed), has the standard QNN building blocks built in, and the same code can later target real IBM or IonQ hardware by changing one line (the `device`).
**Qiskit** is the best alternative if you specifically want IBM hardware, but building and training a QNN takes more boilerplate there. **TensorFlow Quantum** is no longer maintained, so I did not use it.

## 5. Why VADER?

The tweets have **no labels**, so supervised learning needs a labeller first.

| Option | Pros | Cons | Verdict |
|---|---|---|---|
| **VADER** (used) | Built **for social media**: understands emojis, slang, CAPS, "!!!", and negation ("not good"). No training needed. Fast (69k tweets in seconds). Transparent, rule-based scores | Misses sarcasm and context. Fixed lexicon. Not a human label | ✅ The best fit for unlabeled tweets on a laptop |
| TextBlob | Simple | Designed for formal text. Ignores emojis and CAPS. Weaker on tweets | ❌ |
| Transformer model (e.g. `cardiffnlp/twitter-roberta-base-sentiment`) | More accurate, understands context | Needs a ~500 MB model plus PyTorch. Slow on CPU for 69k tweets | Good upgrade (see §7) |
| Human labelling | The true ground truth | Weeks of work for thousands of tweets | ❌ Not feasible here |

VADER only **creates the labels**. The QNN then learns to predict them from the words. Because of that, the score measures "how well the QNN imitates VADER", which is why the report calls it *VADER sentiment*, not *true sentiment*.

## 6. Other tools: what, why, and alternatives

| Tool | Used for | Why | Alternative |
|---|---|---|---|
| Python 3.11 (separate conda env `.qnn-env`) | Running everything | Your system Python is 3.8, and current PennyLane needs 3.10 or newer. A separate env leaves your Anaconda untouched | Docker, or `uv` |
| pandas / NumPy | Loading and cleaning tables | Standard | Polars (faster, not needed at this size) |
| scikit-learn | Scaling, PCA/SVD/LDA, TF-IDF, splits, baselines, metrics | Standard, reliable, fits on training data only | — |
| Pillow | Reading and resizing images | Lightweight | OpenCV (heavier, not needed) |
| PCA | Compressing tables and images to the qubit count | Keeps the most variance in a few numbers | Autoencoder (needs a DL framework), feature selection |
| TF-IDF + SVD + LDA | Text to 6 numbers | TF-IDF is the standard bag-of-words; SVD handles sparse text; LDA adds supervision | Sentence embeddings (needs a transformer model) |
| matplotlib | Training curves and confusion matrices | Standard | — |

**Not used, and why**
- **Real quantum hardware.** Training needs thousands of circuit evaluations per epoch; with queues and noise that would take days. Simulation gives the exact result the ideal hardware would.
- **PyTorch / TensorFlow.** Not needed: PennyLane's built-in autograd handles it, and skipping them saves about 2 GB.
- **Pretrained CNN features for images (ResNet, EfficientNet).** These would likely raise dataset 3 to over 85%, but they need PyTorch plus model downloads, and most of the accuracy would then come from the classical CNN. Listed as a next step.
- **Quantum kernel / QSVM.** A different QML approach that scales badly: it needs N² circuit runs (about 1.6M for 1,260 images). The variational QNN scales linearly.
- **Accuracy as the only metric.** F1 (macro) and ROC-AUC are reported too, because datasets 1 and 3 are imbalanced.

**Honest conclusion on "quantum"**
- The QNNs work: they clearly beat the majority baseline on all four tasks.
- They match small classical models of similar size. They **do not outperform** good classical models. Full-feature logistic regression wins on text (69.9% vs 57.8%).
- This matches current research: on small classical datasets, today's QNNs show **no proven advantage**. Their value here is learning and research: a working, leak-free pipeline that can move to real hardware.

## 7. How to improve (next steps)
1. **Images:** use a pretrained CNN as a feature extractor, then PCA to 8, then the QNN (a hybrid model). This is the biggest expected gain.
2. **Tweets:** use sentence-transformer embeddings instead of TF-IDF, and a transformer labeller instead of VADER (or a few hundred human-labelled tweets to measure VADER's error).
3. **Circuit:** add *data re-uploading* (encode the features again between layers), which makes the QNN much more expressive at the same qubit count.
4. **Statistics:** repeated CV and several random seeds for datasets 1 and 2, to put error bars on every number.
5. **Hardware:** run the trained circuit (inference only) on IBM Quantum through `pennylane-qiskit` to see the effect of noise.

## 8. How to run
```bash
./run_all.sh                         # all four (~10 min on a laptop CPU)
./.qnn-env/bin/python 01_case_timeline_qnn.py   # or a single dataset
```
To recreate the environment: `conda create -p .qnn-env python=3.11 && .qnn-env/bin/pip install -r requirements.txt`

| File | Contents |
|---|---|
| `common/qnn.py` | QNN class, preprocessing helper, baselines, evaluation, plots |
| `01_…py` – `04_…py` | One pipeline per dataset: load → preprocess → split → reduce → QNN + baselines |
| `results/*.json` / `*.png` / `logs/*.log` | Metrics, plots, full console output |
