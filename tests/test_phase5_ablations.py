"""Tests for the Phase 5 ablation switches (mean shrinkage, WavLM layer modes)."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import calibration as cal  # noqa: E402
import train_mood as tm  # noqa: E402


@pytest.fixture
def data():
    rng = np.random.default_rng(5)
    groups = np.repeat(np.arange(1, 7), 30)
    X = rng.normal(size=(len(groups), 4)) + groups[:, None]
    return X, groups


def test_mean_shrink_formula():
    rows = np.array([[1.0, 2.0], [3.0, 6.0]])
    pm = np.array([10.0, 0.0])
    mu, _ = cal.fit_stats(rows, prior_mean=pm, mean_shrink=2.0)
    np.testing.assert_allclose(mu, (2 * rows.mean(0) + 2 * pm) / 4)
    mu0, _ = cal.fit_stats(rows, prior_mean=pm, mean_shrink=0.0)
    np.testing.assert_allclose(mu0, rows.mean(0))


@pytest.mark.parametrize("k", [2, 5])
def test_mean_shrink_prior_uses_training_speakers_only(data, k):
    X, groups = data
    plan = cal.make_plan(groups, pool_size=20, seed=0)
    tr, te = np.where(groups < 5)[0], np.where(groups >= 5)[0]
    _, s1 = tm.calibrate_split(X, groups, tr, plan, k, mean_shrink=5.0)
    X2 = X.copy()
    X2[plan.eval_indices(te)] += 100
    _, s2 = tm.calibrate_split(X2, groups, tr, plan, k, mean_shrink=5.0)
    for s in (5, 6):
        np.testing.assert_array_equal(s1[s][0], s2[s][0])
    # the test speaker mean is pulled toward the training-speaker mean
    _, s0 = tm.calibrate_split(X, groups, tr, plan, k)
    prior = np.mean([X[groups == s].mean(0) for s in range(1, 5)], 0)
    assert np.all(np.abs(s1[6][0] - prior) <= np.abs(s0[6][0] - prior) + 1e-12)


def test_default_is_unchanged(data):
    X, groups = data
    plan = cal.make_plan(groups, pool_size=20, seed=0)
    tr = np.where(groups < 5)[0]
    a, _ = tm.calibrate_split(X, groups, tr, plan, 5)
    b, _ = tm.calibrate_split(X, groups, tr, plan, 5, mean_shrink=0.0)
    np.testing.assert_array_equal(a, b)


torch = pytest.importorskip("torch")


@pytest.mark.parametrize("mode", ["uniform", "last"])
def test_layer_modes(mode):
    import wavlm_ser as w
    old = w.HEAD["layer_mode"]
    w.HEAD["layer_mode"] = mode
    try:
        m = w.make_head(5, 3)
    finally:
        w.HEAD["layer_mode"] = old
    lw = m.layer_weights().detach().numpy()
    assert np.isclose(lw.sum(), 1)
    if mode == "uniform":
        np.testing.assert_allclose(lw, 0.2)
    else:
        np.testing.assert_allclose(lw, [0, 0, 0, 0, 1], atol=1e-6)
    assert all(p.shape != (5,) for p in m.parameters())      # not trainable
