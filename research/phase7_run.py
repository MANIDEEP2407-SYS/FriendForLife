"""
Phase 7: cross-language and cross-corpus evaluation (config: research/configs/phase7.json).

  --part svm       SVM x 4 feature sets, all targets, k grid, m0 = 5 (+ m0 = 0 sensitivity)
  --part wavlm     frozen WavLM heads (--models large base_plus)
  --part tgat      TGAT, all targets, k grid, m0 = 5
  --part late      WavLM-large mlp + TGAT probability average (no training)
  --part within    within-language GroupKFold references on the same scored clips
  --part control   label-shuffle control
  --part summary   tables -> research/results/phase7/summary.md
Prerequisites: python crosslingual.py --egemaps --windows
Finished runs are skipped, so every part can be resumed.
"""

import argparse
import functools
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import calibration as cal  # noqa: E402
import crosslingual as cl  # noqa: E402
import train_mood as tm  # noqa: E402

CFG = json.load(open(os.path.join(HERE, "configs", "phase7.json")))
P2CFG = json.load(open(os.path.join(HERE, "configs", "phase2.json")))
P3CFG = json.load(open(os.path.join(HERE, "configs", "phase3.json")))
OUT = os.path.join(HERE, "results", "phase7")
PREDS = os.path.join(OUT, "preds")
TARGETS = CFG["targets"]
SEEDS = CFG["calibration_seeds"]
MS = tuple(CFG["model_seeds"])
M0 = CFG["mean_shrink_main"]
M0S = CFG["mean_shrink_sensitivity"]
assert tm.SHRINK == CFG["shrink_n0"] and tuple(CFG["corpora"]) == cl.CORPORA


@functools.lru_cache(1)
def data():
    return cl.load_all()


def commit():
    import phase2_run as p2
    return p2.commit()


def done_ids(part):
    p = os.path.join(OUT, f"{part}.jsonl")
    return {json.loads(l)["id"] for l in open(p)} if os.path.exists(p) else set()


def plan_for(target, seed, groups):
    return cal.make_plan(groups, pool_size=TARGETS[target]["pool_size"], protocol="A", seed=seed)


def scored(target, seed, groups, te):
    """Common evaluation set of a target: clips outside the pools of speakers feasible at max k."""
    plan = plan_for(target, seed, groups)
    spk = np.intersect1d(plan.feasible_speakers(max(TARGETS[target]["k"])), np.unique(groups[te]))
    return plan.eval_indices(te[np.isin(groups[te], spk)])


def rid(target, system, k, seed, m0):
    return f"{target}__{system}__k{k}_s{seed}" + ("" if k == 0 or m0 == M0 else "_m0-0")


def cells(target, with_m0_0):
    """k = 0 is one fit (seed None); every other cell is (k, seed, m0)."""
    ks = [k for k in TARGETS[target]["k"] if k]
    return [(0, None, M0)] + [(k, s, m) for m in ([M0, M0S["m0"]] if with_m0_0 else [M0])
                              for s in SEEDS for k in ks]


def is_done(done, target, system, k, seed, m0):
    return rid(target, system, k, SEEDS[-1] if seed is None else seed, m0) in done


def save(part, target, system, k, seed, m0, te, proba, **extra):
    """te/proba: predictions for (a superset of) the scored clips. k = 0 -> all-clips record plus
    one record per calibration seed, each on that seed's evaluation set."""
    d = data()
    y, groups, corpus = d["mood"], d["actor"], d["corpus"]
    os.makedirs(PREDS, exist_ok=True)
    sets = ([("all", te)] + [(s, scored(target, s, groups, te)) for s in SEEDS] if k == 0
            else [(seed, scored(target, seed, groups, te))])
    pos = {c: i for i, c in enumerate(te)}
    for s, idx in sets:
        p = proba[[pos[i] for i in idx]]
        assert np.isfinite(p).all()
        m = tm.full_metrics(y[idx], p.argmax(1))
        for c in np.unique(corpus[idx]):
            q = corpus[idx] == c
            m[f"macro_f1_{cl.CORPORA[c]}"] = tm.full_metrics(y[idx][q], p[q].argmax(1))["macro_f1"]
        rec = dict(id=rid(target, system, k, s, m0), target=target, system=system, k=k, calib_seed=s,
                   mean_shrink=m0 if k else None, n_eval=len(idx),
                   n_speakers=int(len(np.unique(groups[idx]))), commit=commit(), **extra, **m)
        np.savez_compressed(os.path.join(PREDS, rec["id"] + ".npz"), idx=idx, proba=p.astype(np.float32))
        with open(os.path.join(OUT, f"{part}.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
    print(f"{rec['id']:58s} F1={rec['macro_f1']:.3f} UAR={rec['uar']:.3f}", flush=True)


def plan_te(target, k, seed, te, groups):
    """(plan, clips to predict). k = 0 predicts every target clip."""
    if k == 0:
        return plan_for(target, 0, groups), te
    return plan_for(target, seed, groups), scored(target, seed, groups, te)


# ---------- SVM ----------

def _svm_job(i, target, kind, k, seed, m0, splits=None):
    """Returns (job position, predicted clips, one-hot predictions, seconds)."""
    d = data()
    y, groups = d["mood"], d["actor"]
    tr, te = cl.split(d["corpus"], TARGETS[target])
    plan, idx = plan_te(target, k, seed, te, groups)
    t = time.time()
    p = np.full((len(y), 4), np.nan)
    for a, b in ([(tr, te)] if splits is None else splits):
        b = np.intersect1d(b, idx)
        if len(b):
            Xn, _ = tm.calibrate_split(d[kind], groups, a, plan, k, seed or 0, mean_shrink=m0)
            p[b] = np.eye(4)[tm.make_models()["SVM"]().fit(Xn[a], y[a]).predict(Xn[b])]
    return i, idx, p[idx], time.time() - t


def _run_parallel(jobs, n_jobs):
    from joblib import Parallel, delayed
    import phase7_run                     # by module name: the cached data() cannot be sent from __main__
    yield from Parallel(n_jobs=n_jobs, return_as="generator_unordered")(
        delayed(phase7_run._svm_job)(i, *j) for i, j in enumerate(jobs))


def part_svm(n_jobs):
    done = done_ids("svm")
    jobs = [(t, kind, *c) for t in TARGETS for kind in CFG["systems_svm"] for c in cells(t, True)
            if not is_done(done, t, f"svm-{kind}", *c)]
    print(f"{len(jobs)} SVM fits", flush=True)
    for i, idx, p, sec in _run_parallel(jobs, n_jobs):
        t, kind, k, seed, m0 = jobs[i]
        save("svm", t, f"svm-{kind}", k, seed, m0, idx, p, seconds=sec)


# ---------- WavLM ----------

def head_cfg(kind="mlp"):
    import wavlm_ser as w
    w.HEAD.update({k: P3CFG["head"][k] for k in ("hidden", "dropout", "lr", "weight_decay", "batch",
                                                 "epochs", "label_smoothing")})
    if kind == "linear":
        w.HEAD["hidden"] = 0


def part_wavlm(tags):
    import wavlm_ser as w
    d = data()
    y, groups = d["mood"], d["actor"]
    done = done_ids("wavlm")
    t0 = time.time()
    for tag in tags:
        E = None
        for target in TARGETS:
            tr, te = cl.split(d["corpus"], TARGETS[target])
            for k, seed, m0 in cells(target, tag == "large"):
                heads = CFG["systems_wavlm"][tag] if m0 == M0 else ["mlp"]
                heads = [h for h in heads if not is_done(done, target, f"wavlm-{tag}_{h}", k, seed, m0)]
                if not heads:
                    continue
                if E is None:
                    E = cl.load_wavlm(tag, d["paths"])
                plan, idx = plan_te(target, k, seed, te, groups)
                Xn, _ = w.calibrate_split(E, groups, tr, plan, k, seed or 0, mean_shrink=m0,
                                          dtype=np.float16)
                for h in heads:
                    head_cfg(h)
                    G = (w.calibrate_extra(d["graph"], groups, tr, plan, k, seed or 0, mean_shrink=m0)
                         if h == "mlp+graph" else None)
                    p, ep, lw = w.run_split(Xn, y, groups, tr, idx, seeds=MS, G=G)
                    save("wavlm", target, f"wavlm-{tag}_{h}", k, seed, m0, idx, p, best_epochs=ep,
                         layer_weights=[round(float(v), 4) for v in lw])
                del Xn
                print(f"   [{time.time() - t0:.0f}s]", flush=True)


# ---------- TGAT ----------

def part_tgat():
    import tgat
    tgat.EPOCHS = P2CFG["tgat_epochs"]
    d = data()
    y, groups = d["mood"], d["actor"]
    X, C, T = cl.load_windows(d)
    done = done_ids("tgat")
    t0 = time.time()
    for target in TARGETS:
        tr, te = cl.split(d["corpus"], TARGETS[target])
        for k, seed, m0 in cells(target, False):
            if is_done(done, target, "tgat", k, seed, m0):
                continue
            plan, idx = plan_te(target, k, seed, te, groups)
            Xn, _ = tgat.calibrate_split(X, T, groups, tr, plan, k, seed or 0, mean_shrink=m0)
            p, ep = tgat.run_split(Xn, C, T, y, groups, tr, idx, seeds=MS)
            save("tgat", target, "tgat", k, seed, m0, idx, p, best_epochs=ep)
            print(f"   [{time.time() - t0:.0f}s]", flush=True)


def load_pred(target, system, k, seed, m0=M0, within=False):
    z = np.load(os.path.join(PREDS, rid(target, system + ("@within" if within else ""), k, seed, m0) + ".npz"))
    return z["idx"], z["proba"]


def part_late():
    done = done_ids("late")
    for target in TARGETS:
        for k, seed, m0 in cells(target, False):
            if is_done(done, target, "wavlm_tgat", k, seed, m0):
                continue
            s = "all" if seed is None else seed
            ia, pa = load_pred(target, "wavlm-large_mlp", k, s)
            ib, pb = load_pred(target, "tgat", k, s)
            assert np.array_equal(ia, ib)
            save("late", target, "wavlm_tgat", k, seed, m0, ia, (pa + pb) / 2)


# ---------- within-language references ----------

def within_splits(target, d):
    """GroupKFold(6) of the target language (LOCO English targets share the joint English CV)."""
    lang = "lolo_en" if target.startswith("loco_") else target
    rows = cl.split(d["corpus"], TARGETS[lang])[1]
    return [(rows[a], rows[b]) for a, b in tm.folds(d["actor"][rows])]


def part_within(n_jobs):
    import tgat
    import wavlm_ser as w
    d = data()
    y, groups = d["mood"], d["actor"]
    done = done_ids("within")
    cs = {t: [(0, None, M0)] + [(max(TARGETS[t]["k"]), s, M0) for s in SEEDS] for t in TARGETS}
    jobs = [(t, kind, *c, within_splits(t, d)) for t in TARGETS for kind in CFG["systems_svm"] for c in cs[t]
            if not is_done(done, t, f"svm-{kind}@within", *c)]
    print(f"{len(jobs)} within-language SVM CVs", flush=True)
    for i, idx, p, sec in _run_parallel(jobs, n_jobs):
        t, kind, k, seed, m0, _ = jobs[i]
        save("within", t, f"svm-{kind}@within", k, seed, m0, idx, p, seconds=sec)

    def deep(system, fit, todo):
        for t in TARGETS:
            te = cl.split(d["corpus"], TARGETS[t])[1]
            for k, seed, m0 in todo(t):
                if is_done(done, t, system + "@within", k, seed, m0):
                    continue
                if t.startswith("loco_"):            # subset of the joint English CV, no new training
                    ia, pa = load_pred("lolo_en", system, k, "all" if seed is None else seed, within=True)
                    q = np.isin(ia, te)
                    save("within", t, system + "@within", k, seed, m0, ia[q], pa[q])
                    continue
                plan, idx = plan_te(t, k, seed, te, groups)
                p = np.full((len(y), 4), np.nan)
                for a, b in within_splits(t, d):
                    b = np.intersect1d(b, idx)
                    if len(b):
                        p[b] = fit(a, b, plan, k, seed or 0, m0)
                save("within", t, system + "@within", k, seed, m0, idx, p[idx])

    E = cl.load_wavlm("large", d["paths"])
    head_cfg()

    def fit_wavlm(a, b, plan, k, seed, m0):
        """Same calls as the cross-language runs, on the rows of this language only."""
        rows = np.where(np.isin(groups, np.unique(groups[np.concatenate([a, b])])))[0]
        loc = lambda v: np.searchsorted(rows, v)  # noqa: E731
        g = groups[rows]
        pl = cal.CalibrationPlan(plan.protocol, plan.seed, plan.pool_size,
                                 {s: loc(plan.pools[s]) for s in np.unique(g)})
        Xn, _ = w.calibrate_split(E[rows], g, loc(a), pl, k, seed, mean_shrink=m0, dtype=np.float16)
        return w.run_split(Xn, y[rows], g, loc(a), loc(b), seeds=MS)[0]
    deep("wavlm-large_mlp", fit_wavlm, lambda t: cs[t])
    del E

    tgat.EPOCHS = P2CFG["tgat_epochs"]
    X, C, T = cl.load_windows(d)

    def fit_tgat(a, b, plan, k, seed, m0):
        Xn, _ = tgat.calibrate_split(X, T, groups, a, plan, k, seed, mean_shrink=m0)
        return tgat.run_split(Xn, C, T, y, groups, a, b, seeds=MS)[0]
    deep("tgat", fit_tgat, lambda t: cs[t][:1])


def part_control():
    import wavlm_ser as w
    d = data()
    y, groups = d["mood"], d["actor"]
    E = cl.load_wavlm("large", d["paths"])
    head_cfg()
    done = done_ids("control")
    for target in CFG["language_targets"]:
        if is_done(done, target, "shuffled", 0, None, M0):
            continue
        tr, te = cl.split(d["corpus"], TARGETS[target])
        ys = y.copy()
        ys[tr] = np.random.default_rng(0).permutation(y[tr])
        Xn, _ = w.calibrate_split(E, groups, tr, plan_for(target, 0, groups), 0, dtype=np.float16)
        save("control", target, "shuffled", 0, None, M0, te,
             w.run_split(Xn, ys, groups, tr, te, seeds=MS)[0])
        del Xn


# ---------- summary ----------

def records():
    out = []
    for part in ("svm", "wavlm", "tgat", "late", "within", "control"):
        p = os.path.join(OUT, f"{part}.jsonl")
        if os.path.exists(p):
            out += [json.loads(l) for l in open(p)]
    return out


def _ms(v):
    return f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}" if len(v) > 1 else f"{v[0]:.3f}"


def part_summary():
    recs = records()
    g = defaultdict(list)
    for r in recs:
        if r["calib_seed"] != "all":
            g[(r["target"], r["system"], r["k"], r["mean_shrink"] not in (None, M0))].append(r)
    L = ["# Phase 7 summary (generated by `research/phase7_run.py --part summary`)\n",
         "Mean ± SD over calibration seeds 0-2 (calibration-draw variability only). Within a target, all "
         "rows and k values share the same scored clips. `@within` = same-language GroupKFold reference. "
         "m0 = 5 unless marked m0=0.\n"]
    for metric, name in (("macro_f1", "Macro-F1"), ("uar", "UAR")):
        L.append(f"\n# {name}\n")
        for t, c in TARGETS.items():
            sysk = sorted({(s, m) for (tt, s, _, m) in g if tt == t}, key=lambda x: ("@within" in x[0], x))
            one = next((v for (tt, *_), v in g.items() if tt == t), None)
            if one is None:
                continue
            L += [f"\n## {t} ({c['protocol']}): train {', '.join(c['train'])}; {one[0]['n_eval']} clips, "
                  f"{one[0]['n_speakers']} speakers\n",
                  "| system | " + " | ".join(f"k={k}" for k in c["k"]) + " |",
                  "|---" * (len(c["k"]) + 1) + "|"]
            for s, m in sysk:
                row = [_ms([r[metric] for r in g[(t, s, k, m)]]) if (t, s, k, m) in g else "—" for k in c["k"]]
                L.append(f"| {s}{' (m0=0)' if m else ''} | " + " | ".join(row) + " |")
    L.append("\n# Zero-shot, all target clips (no pools removed)\n\n| target | system | n | macro-F1 | UAR | "
             "recall (calm, happy, sad, stressed) | confusion (rows true) |\n|---|---|---|---|---|---|---|")
    order = list(TARGETS)
    for r in sorted((r for r in recs if r["calib_seed"] == "all"),
                    key=lambda r: (order.index(r["target"]), r["system"])):
        L.append(f"| {r['target']} | {r['system']} | {r['n_eval']} | {r['macro_f1']:.3f} | {r['uar']:.3f} | "
                 f"{r['per_class_recall']} | `{r['confusion']}` |")
    open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True,
                    choices=["svm", "wavlm", "tgat", "late", "within", "control", "summary"])
    ap.add_argument("--models", nargs="+", default=["large", "base_plus"])
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    {"svm": lambda: part_svm(a.jobs), "wavlm": lambda: part_wavlm(a.models), "tgat": part_tgat,
     "late": part_late, "within": lambda: part_within(a.jobs), "control": part_control,
     "summary": part_summary}[a.part]()
