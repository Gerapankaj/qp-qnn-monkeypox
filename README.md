# Quantum Neural Networks on Monkeypox Data

A quantum neural network (QNN), built in [PennyLane](https://pennylane.ai), trained on four public Kaggle monkeypox datasets. Each QNN is compared against two classical models trained on exactly the same inputs.

This repo also contains **QFA-Net** ([`QAttn_Hybrid_Monkeypox/`](QAttn_Hybrid_Monkeypox)), a hybrid quantum-attention model for the skin lesion images. It is a work in progress: the code is verified, but the full training has not been run yet.

## Results

| Dataset | Task | Qubits | QNN | Logistic regression | Small neural net (MLP) | Always guess most common |
|---|---|---|---|---|---|---|
| Case timeline | Was the patient hospitalised? | 6 | **81.7%** | 78.0% | 79.3% | 61.0% |
| Countrywise cases | Will next week's cases rise? | 4 | **61.7%** | 51.8% | 66.7% | 33.3% |
| Skin lesion images | Monkeypox or another disease? (5-fold CV) | 8 | **63.2% ± 8.8** | 62.3% | 62.3% | 55.3% |
| Tweets | VADER sentiment (negative / neutral / positive) | 6 | **57.8%** | 58.4% | 58.7% | 33.3% |

The QNN beats guessing on all four tasks and performs about as well as classical models of a similar size. **It shows no quantum advantage**, which matches current research on small classical datasets. The circuits run on a noise-free simulator, not real quantum hardware.

The full write-up, covering every preprocessing step, why PennyLane and VADER were chosen, the alternatives considered and the limitations, is in **[REPORT.md](REPORT.md)**.

<p>
<img src="results/01_case_timeline_-_hospitalisation.png" width="49%">
<img src="results/02_countrywise_-_next-week_trend.png" width="49%">
<img src="results/03_skin_lesion_-_monkeypox_vs_others.png" width="49%">
<img src="results/04_tweets_-_vader_sentiment.png" width="49%">
</p>

## The quantum model

```
features scaled to [0, π] → AngleEmbedding (one feature per qubit)
  → StronglyEntanglingLayers × 3 (trainable rotations + CNOTs)
  → ⟨Z⟩ on qubit 0 (two classes) or qubits 0–2 (three classes) → scale + bias → sigmoid / softmax
```
It is trained with Adam on cross-entropy loss, using PennyLane's `default.qubit` state-vector simulator, and has 38 to 74 trainable parameters.

## Repository layout

| Path | Contents |
|---|---|
| `common/qnn.py` | QNN class, preprocessing helper, classical baselines, evaluation and plots |
| `01_case_timeline_qnn.py` | Hospitalisation from patient records |
| `02_countrywise_trend_qnn.py` | Next-week case trend per country |
| `03_skin_lesion_qnn.py` | Monkeypox vs other skin lesions, patient-grouped 5-fold CV |
| `04_tweets_sentiment_qnn.py` | VADER-labelled tweet sentiment |
| `results/` | Metrics (`.json`), charts (`.png`) and full console logs (`logs/`) |
| `REPORT.md` | Detailed report |
| `QAttn_Hybrid_Monkeypox/` | QFA-Net hybrid quantum-attention model (Colab notebook + script, smoke-test outputs) |

## How to run

Requires Python 3.10 or newer.

```bash
git clone <this repo> && cd <repo folder>
./download_data.sh                                   # fetches the 4 Kaggle datasets (~130 MB)
python3 -m venv .qnn-env && .qnn-env/bin/pip install -r requirements.txt
./run_all.sh                                         # about 10 minutes on a laptop CPU
```

## Data

The datasets are **not included** in this repo. Run `./download_data.sh` to fetch them from Kaggle:

- [Monkeypox Dataset](https://www.kaggle.com/datasets/deepcontractor/monkeypox-dataset-daily-updated) (deepcontractor)
- [MonkeyPox Cases_Countrywise Data](https://www.kaggle.com/datasets/aravindas01/monkeypox-cases-countrywise-data) (aravindas01)
- [Monkeypox Skin Lesion Dataset](https://www.kaggle.com/datasets/nafin59/monkeypox-skin-lesion-dataset) (nafin59)
- [Monkeypox Tweets](https://www.kaggle.com/datasets/vencerlanz09/monkeypox-tweets) (vencerlanz09)

Each dataset is subject to its own licence on Kaggle. The data dates from 2022.

## Limitations

- The hospitalisation labels mostly reflect how each country reported cases, not medical risk.
- The tweet model learns to imitate VADER's scores, not human judgement.
- Test sets are small (82 to 2,250 samples), so differences of a few points between models are not statistically meaningful.
- This is a research and learning project, **not a medical diagnostic tool**.

## License

The code in this repository is released under the [MIT License](LICENSE). The datasets are not covered by it: each keeps its own licence on Kaggle.
