"""Reproduce the uplift protocol of Diemert et al. (2021), "A Large Scale Benchmark
for Individual Treatment Effect Prediction and Uplift Modeling" (arXiv 2111.10106).

The paper benchmarks linear uplift models on CRITEO-UPLIFT v2 with 80/20 train/test
splits, grid search with stratified 5-fold CV on the train set, and AUUC computed on
test subsamples of growing size (1k, 5k, 50k, 1M, full) to show when models become
separable. It also checks treatment predictability (C2ST, its Table 3) and outcome
predictability (improvement over a dummy classifier, its Table 4)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from abkit.uplift import qini_coefficient

C_GRID = [1e0, 1e2, 1e4, 1e6, 1e8]         # paper: LR for TM and CVT
ALPHA_GRID = [1e-8, 1e-6, 1e-4, 1e-2, 1e0]  # paper: Ridge for MOM


def _lr(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000))


def _ridge(a):
    return make_pipeline(StandardScaler(), Ridge(alpha=a))


class TwoModel:
    """TM: one logistic regression per arm."""
    name = "Two-Model (LR)"

    def __init__(self, C: float = 1.0):
        self.C = C

    def fit(self, X, y, t):
        t = np.asarray(t).astype(bool)
        self.m1 = _lr(self.C).fit(X[t], y[t])
        self.m0 = _lr(self.C).fit(X[~t], y[~t])
        return self

    def predict(self, X):
        return self.m1.predict_proba(X)[:, 1] - self.m0.predict_proba(X)[:, 1]


class ClassVariableTransformation:
    """CVT (Jaskowski & Jaroszewicz 2012): classify z = 1{y == t}; uplift = 2 P(z) - 1.
    Exact only for a 50/50 split, so arms are reweighted to equal total weight."""
    name = "CVT (LR)"

    def __init__(self, C: float = 1.0):
        self.C = C

    def fit(self, X, y, t):
        t = np.asarray(t).astype(int)
        z = (np.asarray(y) == t).astype(int)
        w = np.where(t == 1, 0.5 / t.mean(), 0.5 / (1 - t.mean()))
        self.m = _lr(self.C).fit(X, z, logisticregression__sample_weight=w)
        return self

    def predict(self, X):
        return 2 * self.m.predict_proba(X)[:, 1] - 1


class ModifiedOutcome:
    """MOM: regress y* = y (t - e) / (e (1 - e)) on X with ridge."""
    name = "MOM (Ridge)"

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, X, y, t):
        t = np.asarray(t, dtype=float)
        e = t.mean()
        self.m = _ridge(self.alpha).fit(X, np.asarray(y) * (t - e) / (e * (1 - e)))
        return self

    def predict(self, X):
        return self.m.predict(X)


PAPER_MODELS = {TwoModel: ("C", C_GRID), ClassVariableTransformation: ("C", C_GRID),
                ModifiedOutcome: ("alpha", ALPHA_GRID)}


def grid_search(Model, param: str, grid, X, y, t, n_splits: int = 5, seed: int = 0) -> pd.DataFrame:
    """Stratified (treatment x outcome) k-fold CV of the Qini coefficient per grid value."""
    X, y, t = np.asarray(X), np.asarray(y), np.asarray(t)
    strata = 2 * t + y
    rows = []
    for v in grid:
        scores = []
        for tr, va in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(X, strata):
            s = Model(**{param: v}).fit(X[tr], y[tr], t[tr]).predict(X[va])
            scores.append(qini_coefficient(y[va], t[va], s))
        rows.append({param: v, "cv_qini": np.mean(scores), "cv_sd": np.std(scores)})
    return pd.DataFrame(rows)


def separability(scores: dict, y, t, sizes, n_rep: int = 20, metric=qini_coefficient,
                 seed: int = 0) -> pd.DataFrame:
    """Metric per model on random test subsamples of each size (the paper's Fig. 4):
    mean and 2.5/97.5% quantiles over n_rep draws. Overlapping bands mean the
    models cannot be told apart at that sample size."""
    rng = np.random.default_rng(seed)
    y, t = np.asarray(y), np.asarray(t)
    rows = []
    for size in sizes:
        reps = 1 if size >= len(y) else n_rep
        idx = [np.arange(len(y)) if reps == 1 else rng.choice(len(y), size, replace=False)
               for _ in range(reps)]
        for name, s in scores.items():
            vals = np.array([metric(y[i], t[i], np.asarray(s)[i]) for i in idx])
            rows.append({"size": min(size, len(y)), "model": name, "mean": vals.mean(),
                         "low": np.quantile(vals, 0.025), "high": np.quantile(vals, 0.975)})
    return pd.DataFrame(rows)


def c2st(X, t, n_samples: int = 300, n_rep: int = 200, seed: int = 0) -> dict:
    """Classifier two-sample test as in the paper's Table 3: is a classifier's held-out
    log loss for predicting treatment from X better than for permuted labels?
    Returns the median losses and a permutation p-value."""
    rng = np.random.default_rng(seed)
    X, t = np.asarray(X), np.asarray(t)
    real, perm = [], []
    for _ in range(n_rep):
        i = rng.choice(len(t), n_samples, replace=False)
        half = n_samples // 2
        for labels, out in ((t[i], real), (rng.permutation(t[i]), perm)):
            if len(np.unique(labels[:half])) < 2:
                continue
            m = _lr(1.0).fit(X[i][:half], labels[:half])
            out.append(log_loss(labels[half:], m.predict_proba(X[i][half:])[:, 1], labels=[0, 1]))
    real, perm = np.array(real), np.array(perm)
    return {"median_loss_treatment": float(np.median(real)), "median_loss_random": float(np.median(perm)),
            "p_value": float((np.sum(perm <= np.median(real)) + 1) / (len(perm) + 1))}


def dummy_improvement(X_tr, y_tr, X_te, y_te, model=None) -> float:
    """Relative log-loss improvement (%) of a classifier over predicting the base rate
    (the paper's Table 4)."""
    model = model or _lr(1.0)
    model.fit(X_tr, y_tr)
    base = np.full(len(y_te), np.mean(y_tr))
    l0 = log_loss(y_te, base, labels=[0, 1])
    l1 = log_loss(y_te, model.predict_proba(X_te)[:, 1], labels=[0, 1])
    return float(100 * (l0 - l1) / l0)
