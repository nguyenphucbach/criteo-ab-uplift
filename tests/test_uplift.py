import numpy as np
import pandas as pd
import pytest

from abkit import policy, uplift


@pytest.fixture(scope="module")
def synthetic():
    """Uplift only where x0 > 0: treated users there visit 10 points more."""
    rng = np.random.default_rng(0)
    n = 40000
    X = rng.normal(size=(n, 3))
    t = (rng.random(n) < 0.8).astype(int)
    p = 0.05 + 0.10 * t * (X[:, 0] > 0)
    y = (rng.random(n) < p).astype(int)
    return X, y, t


def test_perfect_score_gets_qini_one_and_random_near_zero(synthetic):
    _, y, t = synthetic
    perfect = y * t - y * (1 - t)
    assert uplift.qini_coefficient(y, t, perfect) == pytest.approx(1.0)
    rnd = np.random.default_rng(1).random(len(y))
    assert abs(uplift.qini_coefficient(y, t, rnd)) < 0.1


def test_qini_matches_scikit_uplift(synthetic):
    sk = pytest.importorskip("sklift.metrics")
    X, y, t = synthetic
    score = X[:, 0] + 0.1 * np.random.default_rng(2).normal(size=len(y))
    assert uplift.qini_coefficient(y, t, score) == pytest.approx(
        sk.qini_auc_score(y, score, t), rel=1e-6)
    assert uplift.auuc(y, t, score) == pytest.approx(sk.uplift_auc_score(y, score, t), rel=1e-6)
    assert uplift.uplift_at_k(y, t, score, 0.3) == pytest.approx(
        sk.uplift_at_k(y, score, t, strategy="overall", k=0.3), rel=1e-6)


@pytest.mark.parametrize("Model", uplift.MODELS[1:])
def test_learners_beat_random(synthetic, Model):
    X, y, t = synthetic
    m = Model(seed=0, n_estimators=50, min_child_samples=100).fit(X[:30000], y[:30000], t[:30000])
    s = m.predict(X[30000:])
    assert uplift.qini_coefficient(y[30000:], t[30000:], s) > 0.1


def test_random_model_is_reproducible(synthetic):
    X, y, t = synthetic
    m = uplift.RandomModel(seed=3).fit(X, y, t)
    assert np.array_equal(m.predict(X), m.predict(X))


def test_decile_table_tracks_true_uplift(synthetic):
    X, y, t = synthetic
    dec = uplift.decile_table(y, t, X[:, 0])
    assert list(dec.decile) == list(range(1, 11)) and dec.n.sum() == len(y)
    top, bottom = dec.observed.iloc[:5].mean(), dec.observed.iloc[5:].mean()
    assert top == pytest.approx(0.10, abs=0.02) and bottom == pytest.approx(0.0, abs=0.01)
    assert (dec.ci_low <= dec.observed).all() and (dec.observed <= dec.ci_high).all()


def test_split_sizes_and_strata():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"treatment": rng.random(10000) < 0.85, "visit": rng.random(10000) < 0.05})
    tr, va, te = uplift.split(df)
    assert (len(tr), len(va), len(te)) == (6000, 2000, 2000)
    assert set(tr.index).isdisjoint(te.index)
    assert te.visit.mean() == pytest.approx(df.visit.mean(), abs=0.002)


def test_policy_curve_ends_at_total_effect(synthetic):
    X, y, t = synthetic
    c = policy.policy_curve(y, t, X[:, 0])
    last = c.iloc[-1]
    assert last.incremental_visits == pytest.approx(last.random_incremental_visits)
    assert last.share_of_total_incremental == pytest.approx(1.0)
    # good score front-loads the effect: top 50% gets nearly all of it
    assert c.loc[c.k == 0.5, "share_of_total_incremental"].item() > 0.85
    prof = policy.add_profit(c, cost_per_user=0.001, value_per_visit=0.05)
    assert policy.best_k(prof).k <= 0.6
