"""Uplift meta-learners (LightGBM base learners) and their evaluation.

Metric definitions follow scikit-uplift: the Qini coefficient and AUUC are the area
between the model curve and the random line, divided by the same area for the
perfect model."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

LGB_PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=63,
                  min_child_samples=500, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.9, verbose=-1, n_jobs=-1)


# ---------- data split ----------

def split(df: pd.DataFrame, outcome: str = "visit", seed: int = 42,
          sizes: tuple[float, float, float] = (0.6, 0.2, 0.2)):
    """Train/validation/test split stratified on treatment x outcome."""
    strata = df["treatment"].astype(int) * 2 + df[outcome].astype(int)
    train, rest = train_test_split(df, train_size=sizes[0], stratify=strata, random_state=seed)
    val, test = train_test_split(rest, train_size=sizes[1] / (sizes[1] + sizes[2]),
                                 stratify=strata.loc[rest.index], random_state=seed)
    return train, val, test


# ---------- learners ----------

def _clf(seed, **kw):
    import lightgbm as lgb
    return lgb.LGBMClassifier(**{**LGB_PARAMS, "random_state": seed, **kw})


def _reg(seed, **kw):
    import lightgbm as lgb
    return lgb.LGBMRegressor(**{**LGB_PARAMS, "random_state": seed, **kw})


class RandomModel:
    name = "Random"

    def __init__(self, seed: int = 0, **_):
        self.seed = seed

    def fit(self, X, y, t):
        return self

    def predict(self, X):
        return np.random.default_rng(self.seed).random(len(X))


class SLearner:
    """One model on [X, t]; uplift = f(X, 1) - f(X, 0)."""
    name = "S-learner"

    def __init__(self, seed: int = 0, **kw):
        self.m = _clf(seed, **kw)

    def fit(self, X, y, t):
        self.m.fit(np.column_stack([X, t]), y)
        return self

    def predict(self, X):
        X = np.asarray(X)
        one, zero = np.ones((len(X), 1)), np.zeros((len(X), 1))
        return (self.m.predict_proba(np.hstack([X, one]))[:, 1]
                - self.m.predict_proba(np.hstack([X, zero]))[:, 1])


class TLearner:
    """Separate outcome models for treated and control."""
    name = "T-learner"

    def __init__(self, seed: int = 0, **kw):
        self.m1, self.m0 = _clf(seed, **kw), _clf(seed, **kw)

    def fit(self, X, y, t):
        t = np.asarray(t).astype(bool)
        X, y = np.asarray(X), np.asarray(y)
        self.m1.fit(X[t], y[t])
        self.m0.fit(X[~t], y[~t])
        return self

    def predict(self, X):
        return self.m1.predict_proba(X)[:, 1] - self.m0.predict_proba(X)[:, 1]


class ClassTransformation:
    """Transformed outcome Z = y (t - e) / (e (1 - e)), with E[Z | X] = uplift(X).

    The classic class transformation (Jaskowski & Jaroszewicz) assumes a 50/50
    split; this propensity-weighted form is its generalization to the 85/15 split."""
    name = "Class transformation"

    def __init__(self, seed: int = 0, **kw):
        self.m = _reg(seed, **kw)

    def fit(self, X, y, t):
        t = np.asarray(t, dtype=float)
        e = t.mean()
        self.m.fit(X, np.asarray(y) * (t - e) / (e * (1 - e)))
        return self

    def predict(self, X):
        return self.m.predict(X)


class XLearner:
    """Kuenzel et al. (2019): impute individual effects with the other arm's model,
    fit effect models per arm, blend with the propensity (constant here)."""
    name = "X-learner"

    def __init__(self, seed: int = 0, **kw):
        self.m1, self.m0 = _clf(seed, **kw), _clf(seed, **kw)
        self.tau1, self.tau0 = _reg(seed, **kw), _reg(seed, **kw)

    def fit(self, X, y, t):
        t = np.asarray(t).astype(bool)
        X, y = np.asarray(X), np.asarray(y)
        self.e = t.mean()
        self.m1.fit(X[t], y[t])
        self.m0.fit(X[~t], y[~t])
        self.tau1.fit(X[t], y[t] - self.m0.predict_proba(X[t])[:, 1])
        self.tau0.fit(X[~t], self.m1.predict_proba(X[~t])[:, 1] - y[~t])
        return self

    def predict(self, X):
        return self.e * self.tau0.predict(X) + (1 - self.e) * self.tau1.predict(X)


def dr_pseudo_outcomes(y, t, mu0, mu1, e: float) -> np.ndarray:
    """AIPW (doubly robust) scores: their mean over any group is an unbiased estimate
    of that group's average uplift, so group CIs come from their standard error."""
    y, t = np.asarray(y, dtype=float), np.asarray(t, dtype=float)
    return mu1 - mu0 + t * (y - mu1) / e - (1 - t) * (y - mu0) / (1 - e)


class DRLearner:
    """Kennedy (2023) DR-learner: cross-fitted outcome models give AIPW pseudo-outcomes,
    which a final regressor maps to uplift. The propensity is the known design share."""
    name = "DR-learner"

    def __init__(self, seed: int = 0, n_folds: int = 2, **kw):
        self.seed, self.n_folds, self.kw = seed, n_folds, kw
        self.final = _reg(seed, **kw)

    def fit(self, X, y, t):
        X, y, t = np.asarray(X), np.asarray(y), np.asarray(t).astype(int)
        self.e = t.mean()
        folds = np.random.default_rng(self.seed).integers(0, self.n_folds, len(y))
        mu0, mu1 = np.empty(len(y)), np.empty(len(y))
        for k in range(self.n_folds):
            tr, te = folds != k, folds == k
            m = TLearner(self.seed, **self.kw).fit(X[tr], y[tr], t[tr])
            mu1[te] = m.m1.predict_proba(X[te])[:, 1]
            mu0[te] = m.m0.predict_proba(X[te])[:, 1]
        self.final.fit(X, dr_pseudo_outcomes(y, t, mu0, mu1, self.e))
        return self

    def predict(self, X):
        return self.final.predict(X)


def segment_effects(psi, segment, alpha: float = 0.05) -> pd.DataFrame:
    """Average uplift per segment from DR pseudo-outcomes, with normal CIs."""
    from scipy import stats

    z = stats.norm.ppf(1 - alpha / 2)
    g = pd.DataFrame({"psi": psi, "segment": segment}).groupby("segment")["psi"]
    out = g.agg(effect="mean", sd="std", n="size")
    se = out.sd / np.sqrt(out.n)
    return out.assign(ci_low=out.effect - z * se, ci_high=out.effect + z * se).drop(columns="sd")


MODELS = [RandomModel, SLearner, TLearner, ClassTransformation, XLearner]


# ---------- metrics ----------

def _cum_at_thresholds(y, t, score):
    order = np.argsort(-score, kind="mergesort")
    y, t, s = np.asarray(y)[order], np.asarray(t)[order], np.asarray(score)[order]
    idx = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    nt = np.cumsum(t)[idx].astype(float)
    n = (idx + 1).astype(float)
    nc = n - nt
    yt = np.cumsum(y * t)[idx].astype(float)
    yc = np.cumsum(y * (1 - t))[idx].astype(float)
    return n, nt, nc, yt, yc


def qini_curve(y, t, score):
    n, nt, nc, yt, yc = _cum_at_thresholds(y, t, score)
    q = yt - np.divide(yc * nt, nc, out=np.zeros_like(yc), where=nc > 0)
    return np.r_[0.0, n], np.r_[0.0, q]


def uplift_curve(y, t, score):
    n, nt, nc, yt, yc = _cum_at_thresholds(y, t, score)
    u = (np.divide(yt, nt, out=np.zeros_like(yt), where=nt > 0)
         - np.divide(yc, nc, out=np.zeros_like(yc), where=nc > 0)) * n
    return np.r_[0.0, n], np.r_[0.0, u]


def _perfect_score(curve, y, t):
    """The best possible ordering for each curve, as scikit-uplift defines it."""
    if curve is qini_curve:
        return y * t - y * (1 - t)
    control_responders = np.sum((y == 1) & (t == 0))
    treated_nonresponders = np.sum((y == 0) & (t == 1))
    summand = y if control_responders > treated_nonresponders else t
    return 2 * (y == t) + summand


def _normalized_area(curve, y, t, score):
    y, t = np.asarray(y), np.asarray(t)
    x, q = curve(y, t, score)
    xp, qp = curve(y, t, _perfect_score(curve, y, t))
    rand = q[-1] * x[-1] / 2
    rand_p = qp[-1] * xp[-1] / 2
    return (np.trapezoid(q, x) - rand) / (np.trapezoid(qp, xp) - rand_p)


def qini_coefficient(y, t, score) -> float:
    return float(_normalized_area(qini_curve, y, t, score))


def auuc(y, t, score) -> float:
    return float(_normalized_area(uplift_curve, y, t, score))


def uplift_at_k(y, t, score, k: float) -> float:
    """Treated minus control response rate among the top k fraction of all users."""
    y, t = np.asarray(y), np.asarray(t).astype(bool)
    top = np.argsort(-np.asarray(score), kind="mergesort")[: int(np.ceil(k * len(y)))]
    yt, tt = y[top], t[top]
    return float(yt[tt].mean() - yt[~tt].mean())


def evaluate(y, t, score) -> dict:
    return {"qini": qini_coefficient(y, t, score), "auuc": auuc(y, t, score),
            **{f"uplift@{int(k*100)}%": uplift_at_k(y, t, score, k) for k in (0.1, 0.2, 0.3)}}


def decile_table(y, t, score, n_bins: int = 10) -> pd.DataFrame:
    """Observed treated-minus-control rate per predicted-uplift decile (1 = top),
    with a 95% Wald CI, next to the mean prediction."""
    df = pd.DataFrame({"y": y, "t": np.asarray(t).astype(bool), "s": score})
    df["decile"] = pd.qcut(-df["s"].rank(method="first"), n_bins, labels=False) + 1
    rows = []
    for d, g in df.groupby("decile"):
        yt, yc = g.y[g.t], g.y[~g.t]
        diff = yt.mean() - yc.mean()
        se = np.sqrt(yt.var() / len(yt) + yc.var() / len(yc))
        rows.append({"decile": d, "predicted": g.s.mean(), "observed": diff,
                     "ci_low": diff - 1.96 * se, "ci_high": diff + 1.96 * se, "n": len(g)})
    return pd.DataFrame(rows)
