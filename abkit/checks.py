"""Experiment validity checks: SRM, covariate balance, randomization, non-compliance."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score


def srm_test(n_treated: int, n_total: int, expected_share: float) -> dict:
    """Chi-square goodness-of-fit of the treated share against the designed share."""
    observed = np.array([n_treated, n_total - n_treated])
    expected = np.array([expected_share, 1 - expected_share]) * n_total
    chi2, p = stats.chisquare(observed, expected)
    return {
        "observed_share": n_treated / n_total,
        "expected_share": expected_share,
        "chi2": float(chi2),
        "p_value": float(p),
    }


def smd(X: pd.DataFrame, t: np.ndarray) -> pd.Series:
    """Standardized mean difference per column: (mean_t - mean_c) / pooled SD."""
    t = np.asarray(t).astype(bool)
    xt, xc = X[t], X[~t]
    pooled = np.sqrt((xt.var() + xc.var()) / 2)
    return ((xt.mean() - xc.mean()) / pooled).rename("smd")


def randomization_auc(
    X: pd.DataFrame, t: np.ndarray, seed: int = 0, max_rows: int = 2_000_000
) -> dict:
    """Train a classifier to predict treatment from features; AUC ~0.5 means random.

    Fit on half, score the other half; the CI comes from the Hanley-McNeil SE.
    """
    import lightgbm as lgb

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))[: min(max_rows, len(X))]
    half = len(idx) // 2
    tr, te = idx[:half], idx[half:]
    t = np.asarray(t)
    clf = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31,
                             random_state=seed, verbose=-1)
    clf.fit(X.iloc[tr], t[tr])
    auc = roc_auc_score(t[te], clf.predict_proba(X.iloc[te])[:, 1])
    n1, n0 = t[te].sum(), len(te) - t[te].sum()
    q1, q2 = auc / (2 - auc), 2 * auc**2 / (1 + auc)
    se = np.sqrt((auc * (1 - auc) + (n1 - 1) * (q1 - auc**2) + (n0 - 1) * (q2 - auc**2)) / (n1 * n0))
    return {"auc": float(auc), "ci_low": float(auc - 1.96 * se), "ci_high": float(auc + 1.96 * se)}


def compliance(t: np.ndarray, exposure: np.ndarray) -> dict:
    t = np.asarray(t).astype(bool)
    e = np.asarray(exposure)
    return {
        "exposed_in_control": int(e[~t].sum()),
        "exposure_rate_control": float(e[~t].mean()),
        "exposure_rate_treated": float(e[t].mean()),
    }
