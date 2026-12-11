"""Shared Quantum Neural Network (variational quantum classifier) used by every dataset script.

Circuit:  AngleEmbedding (one feature -> one qubit, RY rotation)
          -> StronglyEntanglingLayers (trainable rotations + CNOT ring)
          -> <Z> measured on qubit 0 (binary) or on the first k qubits (k classes)
A tiny classical scale + bias maps the expectation values to logits.
Training: Adam on binary / categorical cross-entropy, gradients by backprop
through PennyLane's statevector simulator (default.qubit).
"""
import json
import time
from pathlib import Path

import numpy as onp
import pennylane as qml
from pennylane import numpy as pnp
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, roc_auc_score)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MinMaxScaler, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)


def reduce_and_scale(X_train, X_test, n_components):
    """Standardize -> PCA to n_components (= number of qubits) -> scale to [0, pi] for angle encoding.
    Every transform is fit on the training split only, so no test information leaks."""
    std = StandardScaler().fit(X_train)
    Xtr, Xte = std.transform(X_train), std.transform(X_test)
    pca = None
    if Xtr.shape[1] > n_components:
        pca = PCA(n_components=n_components, random_state=0).fit(Xtr)
        Xtr, Xte = pca.transform(Xtr), pca.transform(Xte)
    mm = MinMaxScaler(feature_range=(0, onp.pi)).fit(Xtr)
    Xtr, Xte = mm.transform(Xtr), onp.clip(mm.transform(Xte), 0, onp.pi)
    explained = float(pca.explained_variance_ratio_.sum()) if pca is not None else 1.0
    return Xtr, Xte, explained


class QNNClassifier:
    def __init__(self, n_qubits, n_classes=2, n_layers=3, lr=0.05, epochs=40,
                 batch_size=32, seed=0):
        self.n_qubits, self.n_classes, self.n_layers = n_qubits, n_classes, n_layers
        self.lr, self.epochs, self.batch_size = lr, epochs, batch_size
        self.rng = onp.random.default_rng(seed)
        self.n_out = 1 if n_classes == 2 else n_classes
        assert self.n_out <= n_qubits, "need at least one qubit per class"
        dev = qml.device("default.qubit", wires=n_qubits)

        @qml.qnode(dev, diff_method="backprop")
        def circuit(x, weights):
            qml.AngleEmbedding(x, wires=range(n_qubits), rotation="Y")
            qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
            return [qml.expval(qml.PauliZ(i)) for i in range(self.n_out)]

        self.circuit = circuit
        shape = qml.StronglyEntanglingLayers.shape(n_layers=n_layers, n_wires=n_qubits)
        self.weights = pnp.array(self.rng.uniform(0, 2 * onp.pi, size=shape), requires_grad=True)
        self.scale = pnp.array(onp.ones(self.n_out) * 3.0, requires_grad=True)
        self.bias = pnp.zeros(self.n_out, requires_grad=True)
        self.history = []

    def n_params(self):
        return int(self.weights.size + self.scale.size + self.bias.size)

    def _logits(self, X, weights, scale, bias):
        out = self.circuit(X, weights)                   # list of (batch,) arrays (broadcasting)
        out = pnp.stack(out, axis=1) if self.n_out > 1 else pnp.reshape(out[0], (-1, 1))
        return out * scale + bias

    def _loss(self, weights, scale, bias, X, y):
        z = self._logits(X, weights, scale, bias)
        if self.n_out == 1:
            z = z[:, 0]
            # numerically stable binary cross-entropy with logits
            return pnp.mean(pnp.maximum(z, 0) - z * y + pnp.log1p(pnp.exp(-pnp.abs(z))))
        z = z - pnp.max(z, axis=1, keepdims=True)
        logp = z - pnp.log(pnp.sum(pnp.exp(z), axis=1, keepdims=True))
        return -pnp.mean(pnp.sum(logp * onp.eye(self.n_classes)[y], axis=1))

    def fit(self, X, y, X_val=None, y_val=None, verbose=True):
        opt = qml.AdamOptimizer(self.lr)
        params = [self.weights, self.scale, self.bias]
        X, y = onp.asarray(X), onp.asarray(y)
        for ep in range(1, self.epochs + 1):
            idx = self.rng.permutation(len(X))
            for s in range(0, len(X), self.batch_size):
                b = idx[s:s + self.batch_size]
                Xb = pnp.array(X[b], requires_grad=False)
                yb = pnp.array(y[b], requires_grad=False)
                params = opt.step(lambda w, sc, bi: self._loss(w, sc, bi, Xb, yb), *params)
            self.weights, self.scale, self.bias = params
            rec = {"epoch": ep,
                   "train_loss": float(self._loss(*params, pnp.array(X), pnp.array(y))),
                   "train_acc": float(accuracy_score(y, self.predict(X)))}
            if X_val is not None:
                rec["test_acc"] = float(accuracy_score(y_val, self.predict(X_val)))
            self.history.append(rec)
            if verbose and (ep == 1 or ep % 5 == 0 or ep == self.epochs):
                print("  epoch %3d  loss %.4f  train_acc %.3f%s" % (
                    ep, rec["train_loss"], rec["train_acc"],
                    "  test_acc %.3f" % rec["test_acc"] if "test_acc" in rec else ""))
        return self

    def predict_proba(self, X):
        z = onp.asarray(self._logits(pnp.array(X), self.weights, self.scale, self.bias))
        if self.n_out == 1:
            p1 = 1 / (1 + onp.exp(-z[:, 0]))
            return onp.stack([1 - p1, p1], axis=1)
        e = onp.exp(z - z.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    def draw(self):
        return qml.draw(self.circuit, decimals=None, show_matrices=False)(onp.zeros(self.n_qubits), self.weights)


def evaluate(name, y_true, proba, labels):
    pred = proba.argmax(axis=1)
    res = {"model": name,
           "accuracy": round(float(accuracy_score(y_true, pred)), 4),
           "f1_macro": round(float(f1_score(y_true, pred, average="macro")), 4),
           "confusion_matrix": confusion_matrix(y_true, pred).tolist()}
    try:
        res["roc_auc"] = round(float(roc_auc_score(y_true, proba[:, 1]) if proba.shape[1] == 2
                                     else roc_auc_score(y_true, proba, multi_class="ovr")), 4)
    except ValueError:
        pass
    print("\n[%s]" % name)
    print(classification_report(y_true, pred, target_names=labels, digits=3, zero_division=0))
    return res


def run_all_models(dataset, Xtr, Xte, ytr, yte, labels, n_classes=2, qnn_kwargs=None, extra=None, save=True):
    """Train QNN + two classical baselines on the *same* reduced features; save results JSON + plot."""
    qnn_kwargs = qnn_kwargs or {}
    n_qubits = Xtr.shape[1]
    print("\n=== QNN: %d qubits, %d classes, train=%d test=%d ===" % (n_qubits, n_classes, len(Xtr), len(Xte)))
    qnn = QNNClassifier(n_qubits=n_qubits, n_classes=n_classes, **qnn_kwargs)
    print(qnn.draw())
    t0 = time.time()
    qnn.fit(Xtr, ytr, Xte, yte)
    qnn_time = time.time() - t0
    results = [dict(evaluate("QNN (PennyLane VQC)", yte, qnn.predict_proba(Xte), labels),
                    train_seconds=round(qnn_time, 1), trainable_params=qnn.n_params())]

    lr = LogisticRegression(max_iter=2000).fit(Xtr, ytr)
    results.append(dict(evaluate("Logistic Regression (classical)", yte, lr.predict_proba(Xte), labels),
                        trainable_params=int(lr.coef_.size + lr.intercept_.size)))
    mlp = MLPClassifier(hidden_layer_sizes=(16,), max_iter=2000, random_state=0).fit(Xtr, ytr)
    results.append(dict(evaluate("MLP 1x16 (classical NN)", yte, mlp.predict_proba(Xte), labels),
                        trainable_params=int(sum(w.size for w in mlp.coefs_) + sum(b.size for b in mlp.intercepts_))))

    majority = onp.bincount(ytr).argmax()
    out = {"dataset": dataset, "labels": labels, "n_train": int(len(Xtr)), "n_test": int(len(Xte)),
           "n_qubits": n_qubits, "qnn_layers": qnn.n_layers, "qnn_epochs": qnn.epochs,
           "majority_class_baseline_acc": round(float((yte == majority).mean()), 4),
           "results": results, "qnn_history": qnn.history}
    out.update(extra or {})
    if save:
        slug = dataset.lower().replace(" ", "_")
        (RESULTS / ("%s.json" % slug)).write_text(json.dumps(out, indent=2))
        _plot(slug, dataset, qnn.history, results, labels)
    print("\nSummary:")
    for r in results:
        print("  %-34s acc=%.3f  f1=%.3f  auc=%s" % (r["model"], r["accuracy"], r["f1_macro"], r.get("roc_auc", "-")))
    print("  %-34s acc=%.3f" % ("Majority-class baseline", out["majority_class_baseline_acc"]))
    return out


def _plot(slug, title, history, results, labels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ep = [h["epoch"] for h in history]
    ax[0].plot(ep, [h["train_acc"] for h in history], label="train acc")
    ax[0].plot(ep, [h["test_acc"] for h in history], label="test acc")
    ax[0].plot(ep, [h["train_loss"] for h in history], label="train loss", linestyle="--")
    ax[0].set_xlabel("epoch"); ax[0].set_title("QNN training"); ax[0].legend()
    cm = onp.array(results[0]["confusion_matrix"])
    ax[1].imshow(cm, cmap="Blues")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax[1].text(j, i, cm[i, j], ha="center", va="center")
    ax[1].set_xticks(range(len(labels))); ax[1].set_xticklabels(labels)
    ax[1].set_yticks(range(len(labels))); ax[1].set_yticklabels(labels)
    ax[1].set_xlabel("predicted"); ax[1].set_ylabel("true"); ax[1].set_title("QNN confusion matrix (test)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(RESULTS / ("%s.png" % slug), dpi=110)
    plt.close(fig)
