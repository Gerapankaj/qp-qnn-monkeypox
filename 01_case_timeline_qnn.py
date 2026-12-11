"""Dataset 1 - Monkeypox Dataset (deepcontractor), file Worldwide_Case_Detection_Timeline.csv
Task: predict whether a confirmed case was HOSPITALISED (Y/N) from patient-level fields.

The other two files in this dataset (Monkey_Pox_Cases_Worldwide.csv, Daily_Country_Wise_Confirmed_Cases.csv)
are country aggregates (only ~100 rows, no label worth predicting), so they are only summarised here.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).parent))
from common.qnn import reduce_and_scale, run_all_models  # noqa: E402

DATA = Path(__file__).parent / "monkeypox-dataset-daily-updated"
N_QUBITS = 6

# ---------------- 1. Load ----------------
df = pd.read_csv(DATA / "Worldwide_Case_Detection_Timeline.csv", dtype=str)
print("raw rows:", len(df))
world = pd.read_csv(DATA / "Monkey_Pox_Cases_Worldwide.csv")
print("countries in aggregate file:", len(world), "| total confirmed:", int(world.Confirmed_Cases.sum()),
      "| top 5:", world.nlargest(5, "Confirmed_Cases")[["Country", "Confirmed_Cases"]].values.tolist())

# ---------------- 2. Preprocess ----------------
df.columns = ["date", "country", "city", "age", "gender", "symptoms", "hosp", "isolated", "travel"]
df = df[df.hosp.isin(["Y", "N"])].copy()          # keep only rows that HAVE the label
print("rows with Hospitalised label:", len(df), df.hosp.value_counts().to_dict())


def age_mid(s):
    """'20-44' -> 32, '35' -> 35, missing -> NaN"""
    nums = [float(n) for n in re.findall(r"\d+", str(s))]
    return np.mean(nums[:2]) if nums else np.nan


X = pd.DataFrame(index=df.index)
X["age"] = df.age.map(age_mid)
X["age_missing"] = X.age.isna().astype(int)
X["age"] = X.age.fillna(X.age.median())
g = df.gender.str.strip().str.lower()
X["male"] = (g == "male").astype(int)
X["gender_missing"] = g.isna().astype(int)
sym = df.symptoms.fillna("").str.lower()
X["symptoms_missing"] = (sym == "").astype(int)
X["sym_fever"] = sym.str.contains("fever").astype(int)
X["sym_skin"] = sym.str.contains("rash|lesion|blister|papule|vesic|pustul|ulcer").astype(int)
X["sym_systemic"] = sym.str.contains("headache|fatigue|myalg|malaise|adenopathy|lymph").astype(int)
X["sym_severe"] = sym.str.contains("encephal|sepsis|pneumon").astype(int)
X["n_symptoms"] = sym.apply(lambda s: 0 if not s else len(re.split(r"[,;]", s)))
X["isolated_yes"] = (df.isolated == "Y").astype(int)
X["travel_yes"] = (df.travel == "Y").astype(int)
X["travel_no"] = (df.travel == "N").astype(int)
X["days_since_2022"] = (pd.to_datetime(df.date) - pd.Timestamp("2022-01-01")).dt.days
top = df.country.value_counts().index[:8]                          # one-hot top countries, rest = other
for c in top:
    X["country_" + c] = (df.country == c).astype(int)
y = (df.hosp == "Y").astype(int).values
print("engineered features (%d):" % X.shape[1], list(X.columns))

# ---------------- 3. Split + reduce to qubit count ----------------
Xtr, Xte, ytr, yte = train_test_split(X.values.astype(float), y, test_size=0.25, stratify=y, random_state=42)
Xtr, Xte, explained = reduce_and_scale(Xtr, Xte, N_QUBITS)
print("PCA %d components keep %.1f%% of variance" % (N_QUBITS, 100 * explained))

# ---------------- 4. QNN + baselines ----------------
run_all_models("01 Case Timeline - Hospitalisation", Xtr, Xte, ytr, yte, ["not hosp.", "hospitalised"],
               qnn_kwargs=dict(n_layers=3, epochs=60, batch_size=16, lr=0.05),
               extra={"pca_variance_kept": round(explained, 4), "features": list(X.columns)})
