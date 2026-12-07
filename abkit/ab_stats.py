"""A/B test inference: z-test, CIs, bootstrap, power, regression adjustment, CACE,
Holm, peeking simulation and an always-valid mSPRT."""
from __future__ import annotations

import numpy as np
from scipy import stats


def _z(alpha: float) -> float:
    return stats.norm.ppf(1 - alpha / 2)


def two_proportion_test(x_t: int, n_t: int, x_c: int, n_c: int, alpha: float = 0.05) -> dict:
    """Pooled two-proportion z-test, unpooled Wald CI for the difference, and a
    delta-method CI for the relative lift (on the log ratio)."""
    p_t, p_c = x_t / n_t, x_c / n_c
    diff = p_t - p_c
    p_pool = (x_t + x_c) / (n_t + n_c)
    se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n_t + 1 / n_c))
    z = diff / se_pool
    p_value = 2 * stats.norm.sf(abs(z))
    se = np.sqrt(p_t * (1 - p_t) / n_t + p_c * (1 - p_c) / n_c)
    zc = _z(alpha)
    se_log = np.sqrt((1 - p_t) / (n_t * p_t) + (1 - p_c) / (n_c * p_c))
    log_rr = np.log(p_t / p_c)
    return {
        "p_treated": p_t, "p_control": p_c,
        "abs_lift": diff, "ci_low": diff - zc * se, "ci_high": diff + zc * se, "se": se,
        "rel_lift": p_t / p_c - 1,
        "rel_ci_low": np.exp(log_rr - zc * se_log) - 1,
        "rel_ci_high": np.exp(log_rr + zc * se_log) - 1,
        "z": z, "p_value": p_value,
    }


def bootstrap_diff_ci(
    x_t: int, n_t: int, x_c: int, n_c: int, n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap CI for p_t - p_c.

    Resampling n binary values with replacement gives a Binomial(n, p_hat) count,
    so this equals the row-level bootstrap without touching 14M rows."""
    rng = np.random.default_rng(seed)
    bt = rng.binomial(n_t, x_t / n_t, n_boot) / n_t
    bc = rng.binomial(n_c, x_c / n_c, n_boot) / n_c
    lo, hi = np.quantile(bt - bc, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def mde(p_c: float, n_t: int, n_c: int, alpha: float = 0.05, power: float = 0.8) -> dict:
    """Minimum detectable absolute (and relative) effect for a two-sided test."""
    se = np.sqrt(p_c * (1 - p_c) * (1 / n_t + 1 / n_c))
    d = (_z(alpha) + stats.norm.ppf(power)) * se
    return {"mde_abs": d, "mde_rel": d / p_c}


def regression_adjusted_ate(y: np.ndarray, t: np.ndarray, X: np.ndarray, alpha: float = 0.05) -> dict:
    """Lin (2013) estimator: OLS of y on t, centered X and t*X, with HC1 robust SEs.

    CUPED-style variance reduction using pre-treatment features. Also returns the
    unadjusted difference in means with its HC1 SE so the CI widths compare."""
    y = np.asarray(y, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    Xc = np.asarray(X, dtype=np.float64)
    Xc = Xc - Xc.mean(axis=0)
    D = np.column_stack([np.ones_like(t), t, Xc, Xc * t[:, None]])
    adj = _ols_hc1(D, y, coef=1)
    raw = _ols_hc1(np.column_stack([np.ones_like(t), t]), y, coef=1)
    zc = _z(alpha)
    return {
        "ate": adj[0], "se": adj[1], "ci_low": adj[0] - zc * adj[1], "ci_high": adj[0] + zc * adj[1],
        "ate_unadj": raw[0], "se_unadj": raw[1],
        "ci_width_reduction": 1 - adj[1] / raw[1],
        "p_value": 2 * stats.norm.sf(abs(adj[0] / adj[1])),
    }


def _ols_hc1(D: np.ndarray, y: np.ndarray, coef: int) -> tuple[float, float]:
    n, k = D.shape
    bread = np.linalg.inv(D.T @ D)
    beta = bread @ (D.T @ y)
    e = y - D @ beta
    De = D * e[:, None]
    meat = De.T @ De
    V = bread @ meat @ bread * n / (n - k)
    return float(beta[coef]), float(np.sqrt(V[coef, coef]))


def cace(y: np.ndarray, t: np.ndarray, d: np.ndarray, alpha: float = 0.05) -> dict:
    """Complier average causal effect: Wald IV estimator ITT_y / ITT_d with
    treatment as the instrument for exposure; SE by the delta method."""
    y, t, d = (np.asarray(a, dtype=np.float64) for a in (y, t, d))
    tb = t.astype(bool)
    n1, n0 = tb.sum(), (~tb).sum()
    itt_y = y[tb].mean() - y[~tb].mean()
    itt_d = d[tb].mean() - d[~tb].mean()
    var_y = y[tb].var(ddof=1) / n1 + y[~tb].var(ddof=1) / n0
    var_d = d[tb].var(ddof=1) / n1 + d[~tb].var(ddof=1) / n0
    cov = np.cov(y[tb], d[tb])[0, 1] / n1 + np.cov(y[~tb], d[~tb])[0, 1] / n0
    est = itt_y / itt_d
    var = (var_y - 2 * est * cov + est**2 * var_d) / itt_d**2
    se = np.sqrt(var)
    zc = _z(alpha)
    return {"cace": est, "se": se, "ci_low": est - zc * se, "ci_high": est + zc * se,
            "itt": itt_y, "first_stage": itt_d}


def holm(p_values: list[float], alpha: float = 0.05) -> list[dict]:
    """Holm-Bonferroni step-down: adjusted p-values and reject decisions."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return [{"p_adj": float(a), "reject": bool(a < alpha)} for a in adj]


def peeking_simulation(
    y: np.ndarray, n_looks: int = 30, n_sims: int = 1000, n_per_arm: int = 100_000,
    alpha: float = 0.05, seed: int = 0,
) -> dict:
    """A/A test on real outcomes: split rows into two random arms, look after each
    of n_looks equal batches, stop at the first p < alpha. Returns the false
    positive rate of peeking vs a single test at the end."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    zc = _z(alpha)
    step = n_per_arm // n_looks
    cuts = np.arange(1, n_looks + 1) * step
    any_hit = end_hit = 0
    for _ in range(n_sims):
        s = rng.choice(y, size=2 * cuts[-1], replace=False)
        a = np.cumsum(s[: cuts[-1]])[cuts - 1]
        b = np.cumsum(s[cuts[-1]:])[cuts - 1]
        pa, pb = a / cuts, b / cuts
        pp = (a + b) / (2 * cuts)
        se = np.sqrt(pp * (1 - pp) * 2 / cuts)
        z = np.divide(pa - pb, se, out=np.zeros_like(se), where=se > 0)
        any_hit += np.any(np.abs(z) > zc)
        end_hit += abs(z[-1]) > zc
    return {"fpr_peeking": any_hit / n_sims, "fpr_fixed": end_hit / n_sims,
            "n_looks": n_looks, "n_sims": n_sims}


def msprt_pvalues(diffs: np.ndarray, ses: np.ndarray, tau: float) -> np.ndarray:
    """Always-valid p-values (normal-mixture mSPRT, Johari et al. 2017).

    diffs/ses are the running difference estimate and its SE at each look; tau is
    the SD of the N(0, tau^2) mixing prior on the effect. Reject when p < alpha
    at any look and the type I error stays <= alpha."""
    v = np.asarray(ses, dtype=float) ** 2
    d = np.asarray(diffs, dtype=float)
    log_lr = 0.5 * np.log(v / (v + tau**2)) + d**2 * tau**2 / (2 * v * (v + tau**2))
    return np.minimum.accumulate(np.minimum(1.0, np.exp(-log_lr)))


def sequential_simulation(
    y: np.ndarray, n_looks: int = 30, n_sims: int = 1000, n_per_arm: int = 100_000,
    alpha: float = 0.05, tau: float | None = None, seed: int = 0,
) -> dict:
    """Same A/A setup as peeking_simulation, comparing naive peeking with mSPRT."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    tau = tau if tau is not None else 0.1 * y.mean()
    step = n_per_arm // n_looks
    cuts = np.arange(1, n_looks + 1) * step
    naive = seq = 0
    zc = _z(alpha)
    for _ in range(n_sims):
        s = rng.choice(y, size=2 * cuts[-1], replace=False)
        a = np.cumsum(s[: cuts[-1]])[cuts - 1]
        b = np.cumsum(s[cuts[-1]:])[cuts - 1]
        pa, pb = a / cuts, b / cuts
        se = np.sqrt(np.maximum(pa * (1 - pa) / cuts + pb * (1 - pb) / cuts, 1e-12))
        naive += np.any(np.abs(pa - pb) / se > zc)
        seq += msprt_pvalues(pa - pb, se, tau)[-1] < alpha
    return {"fpr_naive": naive / n_sims, "fpr_msprt": seq / n_sims, "tau": tau}
