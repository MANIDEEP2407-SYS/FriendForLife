"""Calibration isolation tests (Phase 1). Run: python -m pytest tests -q"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import calibration as cal  # noqa: E402
import train_mood as tm  # noqa: E402

N_SPK, PER_SPK, DIM = 6, 30, 5


@pytest.fixture
def data():
    rng = np.random.default_rng(42)
    groups = np.repeat(np.arange(1, N_SPK + 1), PER_SPK)
    y = rng.integers(0, 4, len(groups))
    X = rng.normal(size=(len(groups), DIM)) + groups[:, None] * 0.5 + y[:, None]
    neutral = np.zeros(len(groups), bool)
    for s in np.unique(groups):          # 3 neutral clips for speaker 1, 8 for the others
        idx = np.where(groups == s)[0]
        neutral[idx[: 3 if s == 1 else 8]] = True
    return X, y, groups, neutral


def logreg():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))


def one_split(groups, test_spk=(5, 6)):
    te = np.where(np.isin(groups, test_spk))[0]
    tr = np.where(~np.isin(groups, test_spk))[0]
    return tr, te


# ---------- 1, 2, 5: evaluation clips cannot influence calibration statistics ----------

@pytest.mark.parametrize("k", [2, 5, 10, 20])
def test_eval_features_do_not_change_test_speaker_stats(data, k):
    X, y, groups, _ = data
    plan = cal.make_plan(groups, pool_size=20, seed=0)
    tr, te = one_split(groups)
    _, stats = tm.calibrate_split(X, groups, tr, plan, k)
    X2 = X.copy()
    ev = plan.eval_indices(te)
    X2[ev] = X2[ev] * 1000 + 50           # wildly change every evaluation clip
    _, stats2 = tm.calibrate_split(X2, groups, tr, plan, k)
    for s in (5, 6):
        np.testing.assert_array_equal(stats[s][0], stats2[s][0])   # means
        np.testing.assert_array_equal(stats[s][1], stats2[s][1])   # standard deviations


def test_stats_equal_stats_of_calibration_clips_only(data):
    X, _, groups, _ = data
    plan = cal.make_plan(groups, pool_size=20, seed=3)
    tr, _ = one_split(groups)
    _, stats = tm.calibrate_split(X, groups, tr, plan, 5, shrink=0)
    c = plan.calibration(5, 5)
    np.testing.assert_allclose(stats[5][0], X[c].mean(0))
    np.testing.assert_allclose(stats[5][1], X[c].std(0))


def test_legacy_function_is_leaky_canary(data):
    """The same check FAILS for the historical personalise(): the test can detect leakage."""
    X, _, groups, _ = data
    m = groups == 5
    a = tm.personalise_transductive(X, groups)[m][0]
    X2 = X.copy()
    X2[np.where(m)[0][1:]] += 100          # change other clips of the speaker
    b = tm.personalise_transductive(X2, groups)[m][0]
    assert not np.allclose(a, b)


def test_eval_feature_change_does_not_change_other_predictions(data):
    """No transduction: an evaluation clip's prediction depends only on itself + calibration."""
    X, y, groups, _ = data
    plan = cal.make_plan(groups, pool_size=20, seed=0)
    split = [one_split(groups)]
    idx, p1 = tm.evaluate_calibrated(X, y, groups, logreg, 5, plan, splits=split, shrink=0)
    X2 = X.copy()
    X2[idx[0]] += 1e3
    idx2, p2 = tm.evaluate_calibrated(X2, y, groups, logreg, 5, plan, splits=split, shrink=0)
    np.testing.assert_array_equal(idx, idx2)
    np.testing.assert_array_equal(p1[1:], p2[1:])


# ---------- 3: calibration clips are never scored ----------

@pytest.mark.parametrize("k", [0, 2, 20])
def test_calibration_clips_not_in_metrics(data, k):
    X, y, groups, _ = data
    plan = cal.make_plan(groups, pool_size=20, seed=1)
    idx, pred = tm.evaluate_calibrated(X, y, groups, logreg, k, plan, splits=tm.folds(groups))
    assert len(np.intersect1d(idx, plan.pool_indices())) == 0
    assert len(idx) == len(pred) == N_SPK * (PER_SPK - 20)


def test_common_eval_set_identical_across_k(data):
    X, y, groups, _ = data
    plan = cal.make_plan(groups, pool_size=20, seed=1)
    sets = [tm.evaluate_calibrated(X, y, groups, logreg, k, plan, splits=tm.folds(groups))[0]
            for k in (0, 2, 5, 10, 20)]
    for s in sets[1:]:
        np.testing.assert_array_equal(sets[0], s)


# ---------- 4: evaluation labels cannot change predictions ----------

@pytest.mark.parametrize("k", [0, 5])
def test_eval_labels_do_not_change_predictions(data, k):
    X, y, groups, _ = data
    plan = cal.make_plan(groups, pool_size=20, seed=0)
    tr, te = one_split(groups)
    idx, p1 = tm.evaluate_calibrated(X, y, groups, logreg, k, plan, splits=[(tr, te)])
    y2 = y.copy()
    y2[te] = (y2[te] + 1) % 4               # every test label changed (incl. calibration clips)
    idx2, p2 = tm.evaluate_calibrated(X, y2, groups, logreg, k, plan, splits=[(tr, te)])
    np.testing.assert_array_equal(idx, idx2)
    np.testing.assert_array_equal(p1, p2)


# ---------- 6: k uses exactly k calibration clips ----------

@pytest.mark.parametrize("k", [2, 5, 10, 20])
def test_k_clips_used(data, k):
    _, _, groups, _ = data
    plan = cal.make_plan(groups, pool_size=20, seed=0)
    for s in np.unique(groups):
        c = plan.calibration(s, k)
        assert len(c) == k and len(set(c)) == k
        assert set(c) <= set(np.where(groups == s)[0])
        np.testing.assert_array_equal(c, plan.pools[s][:k])     # nested: k-shot ⊂ larger k
    tr, _ = one_split(groups)
    train_sets = cal.train_calibration(groups, tr, k, "A", 0)
    assert all(len(c) == k for c in train_sets.values())


# ---------- 7: k = 0 equals the original non-personalised baseline ----------

def test_k0_equals_original_baseline(data):
    X, y, groups, _ = data
    plan = cal.make_plan(groups, pool_size=20, seed=0)
    idx, pred = tm.evaluate_calibrated(X, y, groups, logreg, 0, plan)
    original = tm.evaluate(X, y, groups, logreg)          # original code path, all clips
    np.testing.assert_array_equal(pred, original[idx])
    Xn, stats = tm.calibrate_split(X, groups, np.arange(len(y)), plan, 0)
    assert Xn is X and stats == {}


# ---------- plan properties and edge cases ----------

def test_plan_deterministic_and_seed_dependent(data):
    _, _, groups, _ = data
    a = cal.make_plan(groups, seed=0)
    b = cal.make_plan(groups, seed=0)
    c = cal.make_plan(groups, seed=1)
    assert all(np.array_equal(a.pools[s], b.pools[s]) for s in a.pools)
    assert any(not np.array_equal(a.pools[s], c.pools[s]) for s in a.pools)


def test_plan_independent_of_other_speakers(data):
    _, _, groups, _ = data
    full = cal.make_plan(groups, seed=0)
    part = cal.make_plan(groups, speakers=[2, 3], seed=0)
    np.testing.assert_array_equal(full.pools[2], part.pools[2])


def test_protocol_a_never_reads_labels(data):
    """make_plan has no label argument; same plan whatever the labels are."""
    _, _, groups, _ = data
    import inspect
    assert "y" not in inspect.signature(cal.make_plan).parameters


def test_protocol_b_neutral_only_and_insufficient(data):
    X, y, groups, neutral = data
    plan = cal.make_plan(groups, protocol="B", seed=0, neutral=neutral)
    assert neutral[plan.pool_indices()].all()
    assert plan.calibration(1, 4) is None                # speaker 1 has only 3 neutral clips
    assert 1 not in plan.feasible_speakers(4) and 2 in plan.feasible_speakers(4)
    idx, _ = tm.evaluate_calibrated(X, y, groups, logreg, 4, plan, splits=tm.folds(groups),
                                    neutral=neutral)
    assert not np.isin(idx, np.where(groups == 1)[0]).any()
    with pytest.raises(ValueError):
        cal.make_plan(groups, protocol="B")


def test_infeasible_test_speaker_rows_are_nan(data):
    X, _, groups, neutral = data
    plan = cal.make_plan(groups, protocol="B", seed=0, neutral=neutral)
    tr = np.where(groups != 1)[0]
    Xn, stats = tm.calibrate_split(X, groups, tr, plan, 4, neutral=neutral)
    assert 1 not in stats and np.isnan(Xn[groups == 1]).all()


def test_constant_and_nan_features_are_safe():
    rows = np.array([[1.0, 5.0, np.nan], [1.0, 7.0, 2.0], [1.0, 9.0, 4.0]])
    mu, sd = cal.fit_stats(rows)
    assert np.all(np.isfinite(mu)) and np.all(np.isfinite(sd)) and np.all(sd > 0)
    assert sd[0] == 1.0                                   # constant feature: centre only
    z = cal.apply_stats(rows[1], mu, sd)
    assert np.isfinite(z).all()
    with pytest.raises(ValueError):
        cal.fit_stats(np.zeros((0, 3)))


def test_shrinkage_uses_prior():
    rows = np.array([[0.0], [0.0001]])
    mu, sd = cal.fit_stats(rows, prior_var=np.array([4.0]), shrink=5)
    assert 1.5 < sd[0] < 2.0


def test_metadata_serialisable(data):
    import json
    _, _, groups, neutral = data
    plan = cal.make_plan(groups, protocol="B", seed=0, neutral=neutral)
    meta = json.loads(json.dumps(plan.metadata(k=4)))
    assert meta["insufficient_speakers"] == ["1"] and meta["k"] == 4


def test_neutral_mask_from_paths():
    m = cal.neutral_mask_from_paths(["ravdess/Actor_01/03-01-01-01-01-01-01.wav",
                                     "ravdess/Actor_01/03-01-02-01-01-01-01.wav",
                                     "cremad/AudioWAV/1001_DFA_NEU_XX.wav",
                                     "cremad/AudioWAV/1001_DFA_ANG_XX.wav"])
    assert m.tolist() == [True, False, True, False]
