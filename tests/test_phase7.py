"""Phase 7: split disjointness, leakage, and equality of the new opt-in code paths."""

import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "research")]
torch = pytest.importorskip("torch")
import calibration as cal  # noqa: E402
import crosslingual as cl  # noqa: E402
import phase7_run as p7  # noqa: E402
import phase7_stats as st  # noqa: E402
import tgat  # noqa: E402
import train_mood as tm  # noqa: E402
import wavlm_ser as w  # noqa: E402

LANG = dict(ravdess="en", cremad="en", cafe="fr", subesco="bn", emozionalmente="it")


def toy():
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(8), 30)
    y = rng.integers(0, 4, len(g))
    E = (rng.normal(size=(len(g), 3, 8)) + g[:, None, None] + y[:, None, None]).astype(np.float16)
    return E, y, g, np.where(g < 5)[0], np.where(g >= 5)[0]


def test_targets_hold_out_the_whole_language_or_corpus():
    corpus = np.repeat(np.arange(5), 3)
    for t in p7.TARGETS.values():
        tr, te = cl.split(corpus, t)
        assert not set(tr) & set(te)
        assert set(t["train"]) | set(t["test"]) == set(cl.CORPORA)
        if "LOLO" in t["protocol"]:
            assert not {LANG[c] for c in t["train"]} & {LANG[c] for c in t["test"]}


@pytest.mark.parametrize("k,m0", [(0, 0.0), (2, 5.0), (20, 0.0)])
def test_half_precision_path_matches_float32(k, m0):
    E, _, g, tr, _ = toy()
    plan = cal.make_plan(g, pool_size=20, seed=0)
    a, _ = w.calibrate_split(E, g, tr, plan, k, mean_shrink=m0)
    b, _ = w.calibrate_split(E, g, tr, plan, k, mean_shrink=m0, dtype=np.float16)
    assert b.dtype == np.float16
    np.testing.assert_allclose(a.astype(np.float16), b, atol=4e-3)


@pytest.mark.parametrize("k", [0, 2, 20])
def test_wavlm_stats_ignore_scored_target_clips(k):
    E, _, g, tr, te = toy()
    plan = cal.make_plan(g, pool_size=20, seed=0)
    ev = plan.eval_indices(te)
    a, _ = w.calibrate_split(E, g, tr, plan, k, mean_shrink=5.0, dtype=np.float16)
    E2 = E.copy()
    E2[ev[1:]] = 77
    b, _ = w.calibrate_split(E2, g, tr, plan, k, mean_shrink=5.0, dtype=np.float16)
    np.testing.assert_array_equal(a[tr], b[tr])
    np.testing.assert_array_equal(a[ev[0]], b[ev[0]])


def _tgat_toy():
    rng = np.random.default_rng(1)
    g = np.repeat(np.arange(6), 25)
    X = rng.normal(size=(len(g), tgat.T_MAX, tgat.N, tgat.D)).astype(np.float32) + g[:, None, None, None]
    X = X.astype(np.float32)
    T = rng.integers(2, tgat.T_MAX, len(g))
    return X, T, g, np.where(g < 4)[0], np.where(g >= 4)[0]


def test_tgat_mean_shrink_default_unchanged_and_in_clip_units():
    X, T, g, tr, te = _tgat_toy()
    plan = cal.make_plan(g, pool_size=20, seed=0)
    a, _ = tgat.calibrate_split(X, T, g, tr, plan, 2)
    b, _ = tgat.calibrate_split(X, T, g, tr, plan, 2, mean_shrink=0.0)
    np.testing.assert_array_equal(a, b)
    _, s = tgat.calibrate_split(X, T, g, tr, plan, 2, mean_shrink=5.0)

    def rows(i):
        return tgat._valid(X[i], T[i]).reshape(-1, tgat.N * tgat.D)
    pm = np.mean([rows(np.where(g == q)[0]).mean(0) for q in np.unique(g[tr])], 0)
    r, m0 = rows(plan.calibration(5, 2)), 5 * T[tr].mean()
    np.testing.assert_allclose(s[5][0], (len(r) * r.mean(0) + m0 * pm) / (len(r) + m0), rtol=1e-4, atol=1e-4)


def test_tgat_mean_shrink_ignores_scored_target_clips():
    X, T, g, tr, te = _tgat_toy()
    plan = cal.make_plan(g, pool_size=20, seed=0)
    ev = plan.eval_indices(te)
    a, _ = tgat.calibrate_split(X, T, g, tr, plan, 5, mean_shrink=5.0)
    X2 = X.copy()
    X2[ev[1:]] = 50
    b, _ = tgat.calibrate_split(X2, T, g, tr, plan, 5, mean_shrink=5.0)
    np.testing.assert_array_equal(a[tr], b[tr])
    np.testing.assert_array_equal(a[ev[0]], b[ev[0]])


def test_linear_head():
    m = w.make_head(3, 8, hidden=0)
    assert [type(x).__name__ for x in m.mlp] == ["Dropout", "Linear"]
    assert m(torch.zeros(2, 3, 8)).shape == (2, 4)


def test_target_labels_never_used():
    """Changing every target label leaves the cross-language predictions unchanged."""
    E, y, g, tr, te = toy()
    plan = cal.make_plan(g, pool_size=20, seed=0)
    Xn, _ = w.calibrate_split(E, g, tr, plan, 5, mean_shrink=5.0, dtype=np.float16)
    ev = plan.eval_indices(te)
    old, w.HEAD["epochs"] = w.HEAD["epochs"], 3
    try:
        a = w.run_split(Xn, y, g, tr, ev, seeds=(0,), device="cpu")[0]
        y2 = y.copy()
        y2[te] = (y2[te] + 1) % 4
        b = w.run_split(Xn, y2, g, tr, ev, seeds=(0,), device="cpu")[0]
    finally:
        w.HEAD["epochs"] = old
    np.testing.assert_allclose(a, b, atol=1e-6)


def test_scored_clips_match_phase6():
    if not (os.path.exists(tm.CACHE) and all(os.path.exists(cl.ml.feature_path(c)) for c in cl.ml.CORPORA)):
        pytest.skip("corpora not available")
    d = cl.load_base()
    for c in cl.ml.CORPORA:
        te = cl.split(d["corpus"], p7.TARGETS[c])[1]
        m, t = cl.ml.load(c), p7.TARGETS[c]
        plan = cal.make_plan(m["actor"], pool_size=t["pool_size"], protocol="A", seed=1)
        own = plan.eval_indices(np.where(np.isin(m["actor"], plan.feasible_speakers(max(t["k"]))))[0])
        np.testing.assert_array_equal(p7.scored(c, 1, d["actor"], te), own + te[0])


def test_statistic_and_permutation(monkeypatch):
    """Identical systems: delta 0, p 1. A perfect system beats a random one. DiD sign is right."""
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(20), 20)
    y = rng.integers(0, 4, 400)
    P = {"good": np.eye(4)[y], "bad": np.eye(4)[rng.integers(0, 4, 400)]}
    monkeypatch.setattr(st.p7, "load_pred", lambda t, s, k, seed, m0, within: (np.arange(400), P[s]))
    kw = dict(targets=["cafe"], n_boot=50, n_perm=200)
    same = st.test([("good@0", 0), ("good@0", 0)], [1, -1], [1, 0], y, g, g * 0, rng, **kw)
    assert same["delta"] == 0 and same["p_perm"] == 1
    r = st.test([("good@0", 0), ("bad@0", 0)], [1, -1], [1, 0], y, g, g * 0, rng, **kw)
    assert r["f1"][0] == 1 and r["delta"] > 0.5 and r["p_perm"] < 0.01 and r["ci_delta"][0] > 0
    dd = st.test([("bad@0", 0), ("good@0", 0), ("good@0", 1), ("good@0", 1)], [1, -1, -1, 1], [1, 0, 3, 2],
                 y, g, g * 0, rng, **kw)
    assert dd["delta"] < -0.5 and dd["p_perm"] < 0.01
