"""Calibration isolation tests for the Temporal GAT window pipeline (Phase 1)."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

torch = pytest.importorskip("torch")
import calibration as cal  # noqa: E402
import tgat  # noqa: E402

N_SPK, PER_SPK = 6, 30


@pytest.fixture
def windows():
    rng = np.random.default_rng(7)
    groups = np.repeat(np.arange(1, N_SPK + 1), PER_SPK)
    n = len(groups)
    T = rng.integers(2, tgat.T_MAX + 1, n)
    X = np.zeros((n, tgat.T_MAX, tgat.N, tgat.D), np.float32)
    for i in range(n):
        X[i, :T[i]] = rng.normal(size=(T[i], tgat.N, tgat.D)) + groups[i]
    return X, T, groups


def split(groups):
    te = np.where(groups >= 5)[0]
    return np.where(groups < 5)[0], te


@pytest.mark.parametrize("k", [2, 5, 20])
def test_eval_windows_do_not_change_stats(windows, k):
    X, T, groups = windows
    plan = cal.make_plan(groups, pool_size=20, seed=0)
    tr, te = split(groups)
    _, s1 = tgat.calibrate_split(X, T, groups, tr, plan, k)
    X2 = X.copy()
    X2[plan.eval_indices(te)] *= 1000
    Xn2, s2 = tgat.calibrate_split(X2, T, groups, tr, plan, k)
    for s in (5, 6):
        np.testing.assert_array_equal(s1[s][0], s2[s][0])
        np.testing.assert_array_equal(s1[s][1], s2[s][1])


def test_stats_from_valid_windows_of_calibration_clips(windows):
    X, T, groups = windows
    plan = cal.make_plan(groups, pool_size=20, seed=0)
    tr, _ = split(groups)
    _, stats = tgat.calibrate_split(X, T, groups, tr, plan, 5, shrink=0)
    c = plan.calibration(6, 5)
    v = np.concatenate([X[i, :T[i]] for i in c]).reshape(-1, tgat.N * tgat.D)
    np.testing.assert_allclose(stats[6][0], v.mean(0), rtol=1e-5)
    np.testing.assert_allclose(stats[6][1], v.std(0), rtol=1e-4)


def test_padding_stays_zero(windows):
    X, T, groups = windows
    plan = cal.make_plan(groups, pool_size=20, seed=0)
    Xn, _ = tgat.calibrate_split(X, T, groups, split(groups)[0], plan, 5)
    for i in range(len(X)):
        assert np.all(Xn[i, T[i]:] == 0)


def test_k0_equals_original_general(windows):
    X, T, groups = windows
    tr, _ = split(groups)
    plan = cal.make_plan(groups, pool_size=20, seed=0)
    Xn, stats = tgat.calibrate_split(X, T, groups, tr, plan, 0)
    np.testing.assert_array_equal(Xn, tgat._norm_general(X, T, tr))
    assert stats == {}


def test_legacy_tgat_personalise_is_leaky_canary(windows):
    X, T, groups = windows
    m = np.where(groups == 5)[0]
    a = tgat.personalise_transductive(X, T, groups)[m[0]]
    X2 = X.copy()
    X2[m[1:]] += 100
    b = tgat.personalise_transductive(X2, T, groups)[m[0]]
    assert not np.allclose(a, b)


def test_gpu_cache_not_fooled_by_reused_ids(windows):
    """_tensors must serve the array it is given, even if a previous array was freed."""
    X, T, groups = windows
    C = np.zeros((len(X), tgat.T_MAX, tgat.N, tgat.N), np.float32)
    for v in (1.0, 2.0, 3.0):
        A = np.full_like(X, v)
        Xb, _, _ = tgat._tensors(A, C, T, np.arange(3))
        assert float(Xb[0, 0, 0, 0]) == v
        del A
