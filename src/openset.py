"""Open-set layer on top of the NSL-KDD classifier.

Two questions about attack types that never appear in training:
  * novelty: can a score separate them from familiar traffic (max-softmax, Isolation Forest,
    Mahalanobis distance to the nearest class mean)?
  * calibration/abstention: does the ANN's confidence drop on them, and can it abstain?

Design rules (the part that makes the numbers trustworthy):
  * 80% of KDDTrain+ trains everything; the other 20% is a validation slice used ONLY to fit
    the calibration temperature and to set alarm thresholds.
  * KDDTest+ is only scored, never used to choose a threshold. (The "oracle" TPR@5%FPR below
    does use test labels to pick its threshold and is reported only as an upper bound.)
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_curve
from sklearn.model_selection import train_test_split

from pipeline import train_model, CLASSES

CLASS_INDEX = {c: i for i, c in enumerate(CLASSES)}


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(log_probs, y_idx):
    """One scalar T minimising validation NLL of softmax(log_probs / T)."""
    def nll(t):
        p = softmax(log_probs / t)
        return -np.mean(np.log(p[np.arange(len(y_idx)), y_idx] + 1e-12))
    return float(minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded").x)


def ece(conf, correct, bins=10):
    """Expected calibration error: weighted gap between confidence and accuracy per bin."""
    edges = np.linspace(0, 1, bins + 1)
    err = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            err += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return err


def tpr_at_fpr(y, s, fpr=0.05):
    f, t, _ = roc_curve(y, s)
    return float(np.interp(fpr, f, t))


def unseen_mask(raw_train, raw_test):
    """True for test rows whose exact attack type never occurs in the training file."""
    return (~raw_test.isin(set(raw_train))).to_numpy()


class MahalanobisScorer:
    """Squared Mahalanobis distance to the nearest class mean, with one pooled covariance."""

    def fit(self, A, labels):
        classes = sorted(set(labels))
        self.means = np.stack([A[labels == c].mean(axis=0) for c in classes])
        scatter = sum((A[labels == c] - m).T @ (A[labels == c] - m)
                      for c, m in zip(classes, self.means))
        cov = scatter / (len(labels) - len(classes))
        self.P = np.linalg.pinv(cov + 1e-6 * np.eye(A.shape[1]))
        return self

    def score(self, A):
        d = [((A - m) @ self.P * (A - m)).sum(axis=1) for m in self.means]
        return np.min(d, axis=0)


class OpenSetDetector:
    """ANN classifier + three novelty scores, with alarm thresholds set on held-out train data."""

    def __init__(self, seed=0, target_fpr=0.05, classes=None, preprocessor=None):
        self.seed, self.quantile = seed, 1 - target_fpr
        self.all_classes = list(classes) if classes else list(CLASSES)
        self.preprocessor = preprocessor          # optional factory for a non-NSL-KDD dataset

    def _A(self, X):
        return np.clip(self.pre.transform(X), 0, None)

    def _log_probs(self, A):
        proba = self.model.predict_proba(A)
        order = [list(self.model.classes_).index(c) for c in self.classes]
        return np.log(np.clip(proba[:, order], 1e-12, 1.0))

    def _scores(self, A, conf):
        return {"max-softmax": 1.0 - conf,
                "isolation forest": -self.iso.score_samples(A),
                "mahalanobis": self.maha.score(A)}

    def fit(self, X, y):
        tr, va = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=self.seed)
        X_fit, y_fit, X_val, y_val = X.iloc[tr], y.iloc[tr], X.iloc[va], y.iloc[va]
        self.val_labels = y_val.to_numpy()
        present = set(y_fit)
        self.classes = [c for c in self.all_classes if c in present]   # a held-out class is absent here
        self.pre, self.model = train_model("ANN", "none", X_fit, y_fit, seed=self.seed, converged=True,
                                          preprocessor=self.preprocessor)
        self.epochs = int(self.model.n_iter_)          # early stopping; hitting max_iter would mean not converged
        self.hit_epoch_cap = self.epochs >= self.model.max_iter
        A_fit = self.pre.transform(X_fit)
        self.maha = MahalanobisScorer().fit(A_fit, y_fit.to_numpy())
        self.iso = IsolationForest(n_estimators=200, random_state=self.seed, n_jobs=-1).fit(A_fit)
        A_val = self._A(X_val)
        lp_val = self._log_probs(A_val)
        self.temperature = fit_temperature(lp_val, y_val.map({c: i for i, c in enumerate(self.classes)}).to_numpy())
        conf_val = softmax(lp_val / self.temperature).max(axis=1)
        self.val_scores = self._scores(A_val, conf_val)
        self.thresholds = {k: float(np.quantile(v, self.quantile)) for k, v in self.val_scores.items()}
        return self

    def evaluate(self, X):
        A = self._A(X)
        lp = self._log_probs(A)
        P = softmax(lp / self.temperature)
        conf = P.max(axis=1)
        return {"pred": np.array(self.classes)[P.argmax(axis=1)], "conf": conf,
                "raw_conf": softmax(lp).max(axis=1), "scores": self._scores(A, conf)}

    def predict(self, X):
        """Per-row output for use in an app: class, confidence, and an 'unknown' alarm."""
        r = self.evaluate(X)
        s, t = r["scores"], self.thresholds
        return pd.DataFrame({
            "predicted": r["pred"], "confidence": r["conf"], "mahalanobis": s["mahalanobis"],
            "unknown": (s["mahalanobis"] > t["mahalanobis"]) | (s["max-softmax"] > t["max-softmax"]),
        }, index=X.index)
