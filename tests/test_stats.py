import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.proportion import proportions_ztest

from abkit import ab_stats, checks


def test_srm_passes_on_designed_ratio_and_flags_mismatch():
    assert checks.srm_test(8500, 10000, 0.85)["p_value"] == pytest.approx(1.0)
    assert checks.srm_test(8700, 10000, 0.85)["p_value"] < 1e-6


def test_smd_zero_for_identical_groups_and_one_for_shift():
    X = pd.DataFrame({"a": [0.0, 1.0, 0.0, 1.0]})
    assert checks.smd(X, np.array([1, 1, 0, 0]))["a"] == 0
    X2 = pd.DataFrame({"a": [1.0, 2.0, 0.0, 1.0]})
    assert checks.smd(X2, np.array([1, 1, 0, 0]))["a"] == pytest.approx(1 / np.sqrt(0.5))


def test_two_proportion_matches_statsmodels():
    r = ab_stats.two_proportion_test(480, 10000, 400, 10000)
    z, p = proportions_ztest([480, 400], [10000, 10000])
    assert r["z"] == pytest.approx(z)
    assert r["p_value"] == pytest.approx(p)
    assert r["ci_low"] < r["abs_lift"] < r["ci_high"]
    assert r["rel_lift"] == pytest.approx(0.2)


def test_wald_ci_covers_truth_about_95_percent():
    rng = np.random.default_rng(1)
    n, pt, pc = 5000, 0.06, 0.05
    hits = 0
    for _ in range(500):
        r = ab_stats.two_proportion_test(rng.binomial(n, pt), n, rng.binomial(n, pc), n)
        hits += r["ci_low"] <= pt - pc <= r["ci_high"]
    assert 0.92 <= hits / 500 <= 0.98


def test_bootstrap_ci_close_to_wald():
    r = ab_stats.two_proportion_test(4800, 100000, 4000, 100000)
    lo, hi = ab_stats.bootstrap_diff_ci(4800, 100000, 4000, 100000, n_boot=20000)
    assert lo == pytest.approx(r["ci_low"], abs=3e-4)
    assert hi == pytest.approx(r["ci_high"], abs=3e-4)


def test_mde_matches_textbook_formula():
    m = ab_stats.mde(0.05, 10000, 10000)
    se = np.sqrt(0.05 * 0.95 * 2 / 10000)
    assert m["mde_abs"] == pytest.approx((1.959964 + 0.841621) * se, rel=1e-4)


def test_regression_adjustment_unbiased_and_narrower():
    rng = np.random.default_rng(0)
    n = 50000
    X = rng.normal(size=(n, 2))
    t = rng.random(n) < 0.5
    y = 0.3 * t + X @ np.array([1.0, -0.5]) + rng.normal(size=n)
    r = ab_stats.regression_adjusted_ate(y, t, X)
    assert r["ci_low"] < 0.3 < r["ci_high"]
    assert r["ci_width_reduction"] > 0.3


def test_cace_scales_itt_by_compliance():
    rng = np.random.default_rng(0)
    n = 200000
    t = rng.random(n) < 0.5
    d = t & (rng.random(n) < 0.4)        # one-sided non-compliance
    y = (rng.random(n) < 0.05 + 0.05 * d).astype(int)
    r = ab_stats.cace(y, t, d)
    assert r["first_stage"] == pytest.approx(0.4, abs=0.01)
    assert r["ci_low"] < 0.05 < r["ci_high"]


def test_holm_step_down():
    out = ab_stats.holm([0.01, 0.04, 0.03])
    assert [o["p_adj"] for o in out] == pytest.approx([0.03, 0.06, 0.06])
    assert [o["reject"] for o in out] == [True, False, False]


def test_peeking_inflates_and_msprt_controls_false_positives():
    y = (np.random.default_rng(0).random(400000) < 0.05).astype(np.int8)
    peek = ab_stats.peeking_simulation(y, n_looks=20, n_sims=300, n_per_arm=40000)
    assert peek["fpr_peeking"] > 0.10
    assert peek["fpr_fixed"] < 0.09
    seq = ab_stats.sequential_simulation(y, n_looks=20, n_sims=300, n_per_arm=40000)
    assert seq["fpr_msprt"] <= 0.06


def test_compliance():
    r = checks.compliance(np.array([1, 1, 0, 0]), np.array([1, 0, 0, 0]))
    assert r["exposed_in_control"] == 0
    assert r["exposure_rate_treated"] == 0.5
