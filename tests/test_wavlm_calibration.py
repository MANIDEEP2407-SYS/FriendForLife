"""Leakage tests for the WavLM embedding pipeline (Phase 3). No model download needed."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch = pytest.importorskip("torch")
import calibration as cal  # noqa: E402
import train_mood as tm  # noqa: E402
import wavlm_ser as w  # noqa: E402

N_SPK, PER_SPK, L, F = 6, 30, 3, 8


@pytest.fixture
def emb():
    rng = np.random.default_rng(3)
    groups = np.repeat(np.arange(1, N_SPK + 1), PER_SPK)
    y = rng.integers(0, 4, len(groups))
    E = (rng.normal(size=(len(groups), L, F)) + groups[:, None, None]
         + y[:, None, None] * 0.8).astype(np.float16)
    return E, y, groups


def split(groups):
    return np.where(groups < 5)[0], np.where(groups >= 5)[0]


@pytest.mark.parametrize("k", [2, 5, 20])
def test_matches_train_mood_protocol(emb, k):
    """Same statistics as the classical pipeline on the flattened vector."""
    E, _, groups = emb
    plan = cal.make_plan(groups, pool_size=20, seed=1)
    tr, _ = split(groups)
    Xn, s1 = w.calibrate_split(E, groups, tr, plan, k, seed=1)
    ref, s2 = tm.calibrate_split(E.reshape(len(E), -1).astype(np.float64), groups, tr, plan, k, seed=1)
    assert s1.keys() == s2.keys()
    np.testing.assert_allclose(Xn.reshape(len(E), -1), ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("k", [2, 5])
def test_eval_clips_do_not_change_stats(emb, k):
    E, _, groups = emb
    plan = cal.make_plan(groups, pool_size=20, seed=0)
    tr, te = split(groups)
    _, s1 = w.calibrate_split(E, groups, tr, plan, k)
    E2 = E.copy()
    E2[plan.eval_indices(te)] = 999
    _, s2 = w.calibrate_split(E2, groups, tr, plan, k)
    for s in (5, 6):
        np.testing.assert_array_equal(s1[s][0], s2[s][0])
        np.testing.assert_array_equal(s1[s][1], s2[s][1])


def test_k0_uses_training_clips_only(emb):
    E, _, groups = emb
    plan = cal.make_plan(groups, pool_size=20, seed=0)
    tr, te = split(groups)
    a, _ = w.calibrate_split(E, groups, tr, plan, 0)
    E2 = E.copy()
    E2[te] = 500
    b, _ = w.calibrate_split(E2, groups, tr, plan, 0)
    np.testing.assert_array_equal(a[tr], b[tr])
    Xt = E[tr].reshape(len(tr), -1).astype(np.float32)
    np.testing.assert_allclose(a[tr].reshape(len(tr), -1).mean(0), 0, atol=1e-4)
    np.testing.assert_allclose(a[te].reshape(len(te), -1),
                               (E[te].reshape(len(te), -1) - Xt.mean(0)) / Xt.std(0), rtol=1e-4)


def test_infeasible_test_speakers_are_nan(emb):
    E, _, groups = emb
    plan = cal.make_plan(groups, pool_size=5, seed=0)
    tr, te = split(groups)
    Xn, _ = w.calibrate_split(E, groups, tr, plan, 10)
    assert np.isnan(Xn[te]).all() and np.isfinite(Xn[tr]).all()


def test_pooling_mean_std():
    h = [np.arange(12, dtype=np.float32).reshape(1, 4, 3), np.ones((1, 4, 3), np.float32)]
    p = w.pool_hidden_states(h)
    assert p.shape == (2, 6)
    np.testing.assert_allclose(p[0], np.r_[h[0][0].mean(0), h[0][0].std(0)])
    np.testing.assert_allclose(p[1], np.r_[np.ones(3), np.zeros(3)])


def test_layer_weights_are_a_distribution():
    m = w.make_head(5, 7)
    lw = m.layer_weights().detach().numpy()
    assert lw.shape == (5,) and np.isclose(lw.sum(), 1) and (lw > 0).all()


def test_eval_labels_do_not_change_predictions(emb):
    """Permuting labels of the evaluation clips leaves the scored probabilities unchanged."""
    E, y, groups = emb
    plan = cal.make_plan(groups, pool_size=20, seed=0)
    tr, te = split(groups)
    w.HEAD["epochs"], old = 3, w.HEAD["epochs"]
    try:
        kw = dict(splits=[(tr, te)], eval_speakers=[5, 6], seeds=(0,), device="cpu")
        i1, p1, _, _ = w.cv_calibrated(E, y, groups, 5, plan, **kw)
        y2 = y.copy()
        ev = plan.eval_indices(te)
        y2[ev] = np.random.default_rng(1).permutation(y2[ev])
        i2, p2, _, _ = w.cv_calibrated(E, y2, groups, 5, plan, **kw)
    finally:
        w.HEAD["epochs"] = old
    np.testing.assert_array_equal(i1, i2)
    np.testing.assert_allclose(p1, p2, rtol=1e-5, atol=1e-6)
    assert not np.isin(i1, plan.pool_indices()).any()


def test_split_scores_only_common_eval_set(emb):
    E, y, groups = emb
    plan = cal.make_plan(groups, pool_size=20, seed=0)
    tr, te = split(groups)
    w.HEAD["epochs"], old = 2, w.HEAD["epochs"]
    try:
        idx, p, _, lw = w.cv_calibrated(E, y, groups, 2, plan, splits=[(tr, te)],
                                        eval_speakers=[5, 6], seeds=(0,), device="cpu")
    finally:
        w.HEAD["epochs"] = old
    np.testing.assert_array_equal(idx, plan.eval_indices(te))
    assert p.shape == (len(idx), 4) and np.allclose(p.sum(1), 1, atol=1e-5)
    assert lw.shape == (L,)


# ---------- Phase 4 early fusion ----------

def _extra(E, groups):
    rng = np.random.default_rng(9)
    return rng.normal(size=(len(E), 5)) + groups[:, None] * 0.5


def test_early_fusion_eval_labels_do_not_change_predictions(emb):
    E, y, groups = emb
    G = _extra(E, groups)
    plan = cal.make_plan(groups, pool_size=20, seed=0)
    tr, te = split(groups)
    w.HEAD["epochs"], old = 3, w.HEAD["epochs"]
    try:
        kw = dict(splits=[(tr, te)], eval_speakers=[5, 6], seeds=(0,), device="cpu", extra=G)
        _, p1, _, _ = w.cv_calibrated(E, y, groups, 5, plan, **kw)
        y2 = y.copy()
        ev = plan.eval_indices(te)
        y2[ev] = (y2[ev] + 1) % 4
        _, p2, _, _ = w.cv_calibrated(E, y2, groups, 5, plan, **kw)
    finally:
        w.HEAD["epochs"] = old
    np.testing.assert_allclose(p1, p2, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("k", [0, 5])
def test_early_fusion_no_transduction(emb, k):
    """Changing speaker 6's evaluation-clip features cannot change speaker 5's predictions."""
    E, y, groups = emb
    G = _extra(E, groups)
    plan = cal.make_plan(groups, pool_size=20, seed=0)
    tr, te = split(groups)
    ev6 = plan.eval_indices(np.where(groups == 6)[0])
    w.HEAD["epochs"], old = 2, w.HEAD["epochs"]
    try:
        kw = dict(splits=[(tr, te)], eval_speakers=[5, 6], seeds=(0,), device="cpu")
        i1, p1, _, _ = w.cv_calibrated(E, y, groups, k, plan, extra=G, **kw)
        E2, G2 = E.copy(), G.copy()
        E2[ev6] = 50
        G2[ev6] = 50
        i2, p2, _, _ = w.cv_calibrated(E2, y, groups, k, plan, extra=G2, **kw)
    finally:
        w.HEAD["epochs"] = old
    s5 = groups[i1] == 5
    np.testing.assert_allclose(p1[s5], p2[s5], rtol=1e-5, atol=1e-6)


def test_extra_calibration_matches_classical(emb):
    E, _, groups = emb
    G = _extra(E, groups)
    plan = cal.make_plan(groups, pool_size=20, seed=0)
    tr, _ = split(groups)
    np.testing.assert_allclose(w.calibrate_extra(G, groups, tr, plan, 5),
                               tm.calibrate_split(G, groups, tr, plan, 5)[0], rtol=1e-5)
    z = w.calibrate_extra(G, groups, tr, plan, 0)
    np.testing.assert_allclose(z[tr].mean(0), 0, atol=1e-5)
