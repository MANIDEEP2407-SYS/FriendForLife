"""
Phase 5a: statistics on saved predictions (no retraining).

For a fixed, pre-registered family of paired comparisons (configs/phase5.json "comparisons"),
on identical clips:
  * speaker-level cluster bootstrap (speakers resampled with replacement within corpus,
    B = n_boot) -> 95% percentile CI of each system's macro-F1 and of the paired difference;
  * paired speaker-level permutation test (each speaker's two prediction sets swapped with
    probability 1/2, n_perm permutations) -> two-sided p of the macro-F1 difference;
  * Holm-Bonferroni correction across the whole family.
Every statistic is averaged over calibration seeds 0, 1, 2 inside each resample.
Writes research/results/phase5/stats.json and stats.md.
"""

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import train_mood as tm  # noqa: E402

CFG = json.load(open(os.path.join(HERE, "configs", "phase5.json")))
OUT = os.path.join(HERE, "results", "phase5")
PRED = {p: os.path.join(HERE, "results", p, "preds") for p in ("phase2", "phase3", "phase4")}


def load_pred(spec, seed):
    """spec = 'phaseN:<id template with {s}>' -> (idx, labels)."""
    phase, tmpl = spec.split(":", 1)
    d = np.load(os.path.join(PRED[phase], tmpl.format(s=seed) + ".npz"))
    pred = d["pred"] if "pred" in d.files else d["proba"].argmax(1)
    return d["idx"], pred


def macro_f1(y, p, w=None, n=4):
    """Weighted (by bootstrap multiplicity w) macro-F1 from a confusion matrix."""
    w = np.ones(len(y)) if w is None else w
    cm = np.bincount(y * n + p, weights=w, minlength=n * n).reshape(n, n)
    tp = np.diag(cm)
    denom = cm.sum(0) + cm.sum(1)
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1e-12), 0.0)
    return f1.mean()


def holm(ps):
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def compare(y, groups, ds, a_spec, b_spec, seeds, rng, n_boot, n_perm):
    """Each calibration seed has its own evaluation set (different pools); the two systems
    must share it within a seed. Speakers are resampled once per replicate and applied to
    every seed's clips; the statistic is the mean over seeds."""
    per_seed = []
    for s in seeds:
        ia, pa = load_pred(a_spec, s)
        ib, pb = load_pred(b_spec, s)
        if not np.array_equal(ia, ib):
            raise ValueError(f"{a_spec} vs {b_spec} seed {s}: different clips")
        per_seed.append((y[ia], groups[ia], ds[ia], pa, pb))
    spk = np.unique(np.concatenate([g for _, g, _, _, _ in per_seed]))
    for _, g, _, _, _ in per_seed:
        if not np.array_equal(np.unique(g), spk):
            raise ValueError("speaker set differs between seeds")
    spk_ds = np.array([ds[groups == s_][0] for s_ in spk])
    pos = [np.searchsorted(spk, g) for _, g, _, _, _ in per_seed]

    def stat(wspk=None, flip=None):
        fa, fb = [], []
        for (yy, _, _, pa, pb), ps in zip(per_seed, pos):
            wts = None if wspk is None else wspk[ps]
            if flip is not None:
                f = flip[ps]
                pa, pb = np.where(f, pb, pa), np.where(f, pa, pb)
            fa.append(macro_f1(yy, pa, wts))
            fb.append(macro_f1(yy, pb, wts))
        return np.mean(fa), np.mean(fb)

    obs_a, obs_b = stat()
    strata = [np.where(spk_ds == c)[0] for c in np.unique(spk_ds)]
    boot = np.empty((n_boot, 3))
    for b in range(n_boot):
        cnt = np.zeros(len(spk))
        for st in strata:
            np.add.at(cnt, rng.choice(st, len(st)), 1)
        fa, fb = stat(wspk=cnt)
        boot[b] = fa, fb, fa - fb
    perm = np.empty(n_perm)
    for j in range(n_perm):
        fa, fb = stat(flip=rng.random(len(spk)) < 0.5)
        perm[j] = fa - fb
    d_obs = obs_a - obs_b
    p = (1 + np.sum(np.abs(perm) >= abs(d_obs) - 1e-12)) / (n_perm + 1)
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    return dict(n_eval=int(np.mean([len(t[0]) for t in per_seed])), n_speakers=int(len(spk)),
                f1_a=float(obs_a), f1_b=float(obs_b), ci_a=ci(boot[:, 0]), ci_b=ci(boot[:, 1]),
                delta=float(d_obs), ci_delta=ci(boot[:, 2]), p_perm=float(p))


def main():
    d = tm.load_features()
    y, groups, ds = d["mood"], d["actor"], d["dataset"]
    rng = np.random.default_rng(CFG["stats_seed"])
    res = []
    for c in CFG["comparisons"]:
        r = compare(y, groups, ds, c["a"], c["b"], CFG["calibration_seeds"], rng,
                    CFG["n_boot"], CFG["n_perm"])
        r.update(name=c["name"], a=c["a"], b=c["b"])
        res.append(r)
        print(f"{c['name']:52s} Δ={r['delta']:+.3f} CI[{r['ci_delta'][0]:+.3f},{r['ci_delta'][1]:+.3f}] "
              f"p={r['p_perm']:.4f}", flush=True)
    adj = holm(np.array([r["p_perm"] for r in res]))
    for r, a in zip(res, adj):
        r["p_holm"] = float(a)
    os.makedirs(OUT, exist_ok=True)
    json.dump(dict(config=CFG, results=res), open(os.path.join(OUT, "stats.json"), "w"), indent=1)
    L = ["# Phase 5 statistics (generated by `research/phase5_stats.py`)\n",
         f"Speaker-level cluster bootstrap (B = {CFG['n_boot']}, speakers resampled within corpus) "
         f"and paired speaker-level permutation test ({CFG['n_perm']} permutations), Holm-corrected "
         f"over the {len(res)} pre-registered comparisons. Macro-F1 averaged over calibration seeds "
         f"{CFG['calibration_seeds']} inside every resample.\n",
         "| comparison (A vs B) | n clips / speakers | macro-F1 A [95% CI] | macro-F1 B [95% CI] | "
         "Δ (A−B) [95% CI] | p (perm.) | p (Holm) |", "|---|---|---|---|---|---|---|"]
    for r in res:
        f = lambda v, c: f"{v:.3f} [{c[0]:.3f}, {c[1]:.3f}]"  # noqa: E731
        L.append(f"| {r['name']} | {r['n_eval']} / {r['n_speakers']} | {f(r['f1_a'], r['ci_a'])} | "
                 f"{f(r['f1_b'], r['ci_b'])} | {r['delta']:+.3f} [{r['ci_delta'][0]:+.3f}, "
                 f"{r['ci_delta'][1]:+.3f}] | {r['p_perm']:.4f} | {r['p_holm']:.4f} |")
    open(os.path.join(OUT, "stats.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
