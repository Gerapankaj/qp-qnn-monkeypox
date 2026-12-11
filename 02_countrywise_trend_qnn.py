"""Dataset 2 - MonkeyPox Cases_Countrywise Data (aravindas01), MONKEYPOX_daily_confirmed_cases.csv
Rows = report dates, columns = 112 countries, values = newly confirmed cases.

There is no label in the file, so we create a forecasting label:
    "Will a country's confirmed cases NEXT week be higher than THIS week?"  (1 = rising, 0 = falling/flat)
from the last 4 weeks of history. Train on earlier weeks, test on later weeks (no look-ahead).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from common.qnn import reduce_and_scale, run_all_models  # noqa: E402

DATA = Path(__file__).parent / "monkeypox-cases-countrywise-data" / "MONKEYPOX_daily_confirmed_cases.csv"
N_QUBITS = 4
LAGS = 4

# ---------------- 1. Load ----------------
raw = pd.read_csv(DATA)
raw = raw.rename(columns={raw.columns[0]: "date"})
raw["date"] = pd.to_datetime(raw["date"])
print("dates:", raw.date.min().date(), "->", raw.date.max().date(), "| rows:", len(raw), "| countries:", raw.shape[1] - 1)

# ---------------- 2. Preprocess ----------------
# report dates are irregular -> put on a daily calendar (missing day = 0 new cases) -> weekly totals.
# Weekly totals remove the weekday reporting artefacts (many countries only report on some days).
daily = raw.set_index("date").sort_index().clip(lower=0).resample("D").sum()
weekly = daily.resample("W-MON").sum()
print("weekly matrix:", weekly.shape)

rows = []
weeks = weekly.index
for country in weekly.columns:
    s = weekly[country].values.astype(float)
    for t in range(LAGS - 1, len(s) - 1):
        hist, nxt = s[t - LAGS + 1:t + 1], s[t + 1]
        if hist.sum() < 5 or nxt == hist[-1]:          # skip inactive windows and exact ties
            continue
        lh = np.log1p(hist)
        rows.append({
            "country": country, "week": weeks[t],
            "log_w0": lh[-1], "log_w1": lh[-2], "log_w2": lh[-3], "log_w3": lh[-4],
            "growth_1w": lh[-1] - lh[-2],                    # log growth vs last week
            "trend_slope": np.polyfit(range(LAGS), lh, 1)[0],  # 4-week log-linear slope
            "log_cum": np.log1p(s[:t + 1].sum()),           # outbreak size so far
            "share_of_peak": hist[-1] / max(s[:t + 1].max(), 1),
            "label": int(nxt > hist[-1]),
        })
data = pd.DataFrame(rows)
feat = [c for c in data.columns if c not in ("country", "week", "label")]
print("samples:", len(data), "| rising share: %.2f" % data.label.mean())

# ---------------- 3. Time-based split ----------------
cut = data.week.quantile(0.7)
tr, te = data[data.week <= cut], data[data.week > cut]
print("train weeks <= %s (%d samples) | test weeks > (%d samples)" % (cut.date(), len(tr), len(te)))
Xtr, Xte, explained = reduce_and_scale(tr[feat].values, te[feat].values, N_QUBITS)
print("PCA %d components keep %.1f%% of variance" % (N_QUBITS, 100 * explained))

# ---------------- 4. QNN + baselines ----------------
run_all_models("02 Countrywise - Next-week trend", Xtr, Xte, tr.label.values, te.label.values,
               ["falling", "rising"],
               qnn_kwargs=dict(n_layers=3, epochs=40, batch_size=32, lr=0.05),
               extra={"pca_variance_kept": round(explained, 4), "features": feat,
                      "split": "time-based, train <= %s" % cut.date()})
