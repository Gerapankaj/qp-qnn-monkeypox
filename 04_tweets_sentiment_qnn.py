"""Dataset 4 - Monkeypox Tweets (vencerlanz09), 16 daily CSVs (19 Aug - 3 Sep 2022)
The tweets have NO sentiment label. Step 1: VADER assigns a sentiment (negative / neutral / positive).
Step 2: the QNN learns to predict that sentiment from the tweet's words alone
        (TF-IDF -> SVD-300 -> LDA-2 + SVD-4 -> 6 qubits).
"""
import html
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

sys.path.insert(0, str(Path(__file__).parent))
from common.qnn import reduce_and_scale, run_all_models  # noqa: E402

DATA = Path(__file__).parent / "monkeypox-tweets"
LABELS = ["negative", "neutral", "positive"]
N_QUBITS = 6
PER_CLASS = 3000

# ---------------- 1. Load ----------------
df = pd.concat([pd.read_csv(f) for f in sorted(DATA.glob("*.csv"))], ignore_index=True)
print("raw tweets:", len(df), "| languages:", df.language.value_counts().head(3).to_dict())

# ---------------- 2. Clean ----------------
df = df[df.language == "en"].copy()


def clean(t):
    t = html.unescape(str(t))
    t = re.sub(r"https?://\S+|www\.\S+", " ", t)     # links
    t = re.sub(r"@\w+", " ", t)                      # @mentions (names carry no sentiment)
    t = re.sub(r"^RT\s+", " ", t)
    t = t.replace("#", " ")                          # keep hashtag word, drop symbol
    return re.sub(r"\s+", " ", t).strip()            # NOTE: case, !, emojis kept - VADER uses them


df["clean"] = df.tweet.map(clean)
df = df[df.clean.str.split().str.len() >= 3]          # drop near-empty tweets
df = df.drop_duplicates("clean")                      # retweet copies / spam
print("after English filter, cleaning, dedupe:", len(df))

# ---------------- 3. VADER sentiment labels ----------------
sia = SentimentIntensityAnalyzer()
df["compound"] = df.clean.map(lambda t: sia.polarity_scores(t)["compound"])
df["label"] = np.select([df.compound <= -0.05, df.compound >= 0.05], [0, 2], default=1)
dist = df.label.map(dict(enumerate(LABELS))).value_counts()
print("VADER label distribution (all tweets):", dist.to_dict())
for lab in range(3):
    ex = df[df.label == lab].sample(2, random_state=1)
    for _, r in ex.iterrows():
        print("  [%s %.2f] %s" % (LABELS[lab], r.compound, r.clean[:110]))

# ---------------- 4. Balanced sample + text features ----------------
sample = df.groupby("label").sample(PER_CLASS, random_state=0)
tr, te = train_test_split(sample, test_size=0.25, stratify=sample.label, random_state=42)
tfidf = TfidfVectorizer(lowercase=True, stop_words="english", min_df=2, ngram_range=(1, 2), max_features=5000)
Ttr, Tte = tfidf.fit_transform(tr.clean), tfidf.transform(te.clean)
svd = TruncatedSVD(n_components=300, random_state=0).fit(Ttr)     # sparse text -> dense 300-d
Str, Ste = svd.transform(Ttr), svd.transform(Tte)
# 6 qubits = 2 supervised LDA axes (directions that best separate the 3 sentiments, fit on TRAIN only)
#          + 4 strongest unsupervised SVD topics. Plain PCA-to-6 kept only ~10% of the text variance
#          and gave ~45% accuracy, because the largest variance directions are topics, not sentiment.
lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto", n_components=2).fit(Str, tr.label)
Ftr = np.hstack([lda.transform(Str), Str[:, :4]])
Fte = np.hstack([lda.transform(Ste), Ste[:, :4]])
Xtr, Xte, explained = reduce_and_scale(Ftr, Fte, N_QUBITS)         # already 6-d: just scale to [0, pi]
print("TF-IDF vocab: %d | SVD-300 keeps %.1f%% of TF-IDF variance | qubit features: LDA-2 + SVD-4"
      % (len(tfidf.vocabulary_), 100 * svd.explained_variance_ratio_.sum()))

# reference: classical model on the FULL TF-IDF (shows how much the 6-qubit bottleneck costs)
full = LogisticRegression(max_iter=3000).fit(Ttr, tr.label)
ref = {"model": "Logistic Regression on full TF-IDF (reference, not 6-d)",
       "accuracy": round(accuracy_score(te.label, full.predict(Tte)), 4),
       "f1_macro": round(f1_score(te.label, full.predict(Tte), average="macro"), 4)}
print("reference:", ref)

# ---------------- 5. QNN + baselines ----------------
run_all_models("04 Tweets - VADER sentiment", Xtr, Xte, tr.label.values, te.label.values, LABELS,
               n_classes=3, qnn_kwargs=dict(n_layers=3, epochs=30, batch_size=32, lr=0.05),
               extra={"vader_distribution_all_tweets": dist.to_dict(), "n_tweets_after_cleaning": int(len(df)),
                      "full_tfidf_reference": ref, "qubit_features": "LDA-2 + SVD-4"})
