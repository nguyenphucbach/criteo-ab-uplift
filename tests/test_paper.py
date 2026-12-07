import numpy as np
import pytest

from abkit import paper, uplift


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    n = 30000
    X = rng.normal(size=(n, 3))
    t = (rng.random(n) < 0.85).astype(int)
    p = 1 / (1 + np.exp(-(-3 + 0.5 * X[:, 1] + 1.2 * t * X[:, 0])))
    y = (rng.random(n) < p).astype(int)
    return X, y, t


@pytest.mark.parametrize("Model", list(paper.PAPER_MODELS))
def test_paper_models_find_uplift(data, Model):
    X, y, t = data
    s = Model().fit(X[:20000], y[:20000], t[:20000]).predict(X[20000:])
    assert uplift.qini_coefficient(y[20000:], t[20000:], s) > 0.15


def test_grid_search_returns_one_row_per_value(data):
    X, y, t = data
    g = paper.grid_search(paper.TwoModel, "C", [1e-4, 1.0], X[:6000], y[:6000], t[:6000], n_splits=3)
    assert list(g.C) == [1e-4, 1.0] and g.cv_qini.notna().all()


def test_separability_bands_shrink_with_size(data):
    X, y, t = data
    sep = paper.separability({"x0": X[:, 0]}, y, t, sizes=[1000, 10000, 10**9], n_rep=10)
    width = (sep.high - sep.low).to_numpy()
    assert width[0] > width[1] >= width[2] == 0
    assert sep["size"].iloc[-1] == len(y)


def test_c2st_random_vs_leaky():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(20000, 2))
    t = (rng.random(20000) < 0.5).astype(int)
    assert paper.c2st(X, t, n_rep=50)["p_value"] > 0.05
    assert paper.c2st(X + 2 * t[:, None], t, n_rep=50)["p_value"] < 0.05


def test_dummy_improvement(data):
    X, y, t = data
    imp = paper.dummy_improvement(X[:20000], y[:20000], X[20000:], y[20000:])
    assert imp > 0
    noise = np.random.default_rng(2).normal(size=(30000, 2))
    assert paper.dummy_improvement(noise[:20000], y[:20000], noise[20000:], y[20000:]) < 1


def test_dr_learner_and_segment_cis(data):
    X, y, t = data
    m = uplift.DRLearner(seed=0, n_estimators=50, min_child_samples=100).fit(X[:20000], y[:20000], t[:20000])
    assert uplift.qini_coefficient(y[20000:], t[20000:], m.predict(X[20000:])) > 0.15
    tl = uplift.TLearner(n_estimators=50, min_child_samples=100).fit(X[:20000], y[:20000], t[:20000])
    mu1 = tl.m1.predict_proba(X[20000:])[:, 1]
    mu0 = tl.m0.predict_proba(X[20000:])[:, 1]
    psi = uplift.dr_pseudo_outcomes(y[20000:], t[20000:], mu0, mu1, t.mean())
    seg = uplift.segment_effects(psi, X[20000:, 0] > 0)
    assert seg.loc[True, "effect"] > seg.loc[False, "effect"]
    assert seg.loc[False, "ci_high"] > seg.loc[False, "effect"] > seg.loc[False, "ci_low"]
