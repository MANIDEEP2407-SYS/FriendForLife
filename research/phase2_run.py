"""
Phase 2: leak-free evaluation of the existing models (configuration: research/configs/phase2.json).

Parts (each writes research/results/phase2/<part>.jsonl, one JSON record per run, and
research/results/phase2/preds/<run id>.npz with evaluation indices + predictions/probabilities):

  classical   plain/graph/both x SVM/GradBoost x Protocol A/B x k x calibration seed (6-fold CV)
  cross       train on one corpus, test on the other, 'both' features, Protocol A k grid
  legacy      historical leaky personalise() scored on the same common evaluation sets
  tgat        TGAT, SVM and TGAT+SVM fusion (Protocol A k grid, Protocol B k grid) x calibration seed
  summary     tables (mean +- SD over calibration seeds) -> research/results/phase2/summary.md

Runs that already exist in the .jsonl are skipped, so a part can be resumed after interruption.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import calibration as cal  # noqa: E402
import train_mood as tm  # noqa: E402

# PHASE2_CFG / PHASE2_OUT override paths (used only for the tiny validation run)
CFG = json.load(open(os.environ.get("PHASE2_CFG", os.path.join(HERE, "configs", "phase2.json"))))
OUT = os.environ.get("PHASE2_OUT", os.path.join(HERE, "results", "phase2"))
PREDS = os.path.join(OUT, "preds")
assert tm.SHRINK == CFG["shrink_n0"], "calibrate_split default shrinkage differs from config"


def commit():
    import subprocess
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                       text=True).strip()
    except Exception:
        return "unknown"


def done_ids(part):
    p = os.path.join(OUT, f"{part}.jsonl")
    return {json.loads(l)["id"] for l in open(p)} if os.path.exists(p) else set()


def record(part, rec, **arrays):
    os.makedirs(PREDS, exist_ok=True)
    np.savez_compressed(os.path.join(PREDS, rec["id"] + ".npz"), **arrays)
    with open(os.path.join(OUT, f"{part}.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")


def metrics(y, pred, ds):
    m = tm.full_metrics(y, pred)
    for k, name in ((0, "ravdess"), (1, "cremad")):
        sel = ds == k
        if sel.any():
            m[f"macro_f1_{name}"] = tm.scores(y[sel], pred[sel])[0]
            m[f"uar_{name}"] = float(tm.full_metrics(y[sel], pred[sel])["uar"])
    return m


def load():
    d = tm.load_features()
    return d, d["mood"], d["actor"], d["dataset"], tm.neutral_mask(d)


def settings():
    """(protocol, k grid, eval-speaker rule) for the CV grids."""
    out = [("A", CFG["protocol_A_k"], "all"), ("B", CFG["protocol_B_k"], "all")]
    out.append(("B", CFG["protocol_B_cremad_only_k"], "cremad"))
    return out


def eval_speakers(plan, ks, rule, groups, ds):
    spk = plan.feasible_speakers(max(ks))
    if rule == "cremad":
        crema = set(np.unique(groups[ds == 1]))
        spk = [s for s in spk if s in crema]
    return spk


# ---------- parts ----------

def _classical_job(kind, mname, protocol, ks, rule, seed):
    d, y, groups, ds, neutral = load()
    plan = cal.make_plan(groups, pool_size=CFG["pool_size"], protocol=protocol, seed=seed,
                         neutral=neutral if protocol == "B" else None)
    spk = eval_speakers(plan, ks, rule, groups, ds)
    out = []
    for k in ks:
        t = time.time()
        idx, pred = tm.evaluate_calibrated(d[kind], y, groups, tm.make_models()[mname], k, plan,
                                           eval_speakers=spk, seed=seed, neutral=neutral)
        rid = f"cv_{kind}_{mname}_{protocol}{'-cremad' if rule == 'cremad' else ''}_k{k}_s{seed}"
        rec = dict(id=rid, features=kind, classifier=mname, protocol=protocol, eval_rule=rule,
                   k=k, calib_seed=seed, n_eval=len(idx), n_speakers=len(spk),
                   seconds=time.time() - t, **metrics(y[idx], pred, ds[idx]))
        out.append((rec, idx, pred))
    return out


def part_classical(n_jobs):
    from joblib import Parallel, delayed
    done = done_ids("classical")
    jobs = []
    for protocol, ks, rule in settings():
        for kind in CFG["features"]:
            for mname in CFG["classifiers"]:
                for seed in CFG["calibration_seeds"]:
                    rid = f"cv_{kind}_{mname}_{protocol}{'-cremad' if rule == 'cremad' else ''}_k{ks[-1]}_s{seed}"
                    if rid not in done:
                        jobs.append((kind, mname, protocol, ks, rule, seed))
    print(f"{len(jobs)} classical jobs", flush=True)
    t0 = time.time()
    for res in Parallel(n_jobs=n_jobs, return_as="generator_unordered")(
            delayed(_classical_job)(*j) for j in jobs):
        for rec, idx, pred in res:
            rec["commit"] = commit()
            record("classical", rec, idx=idx, pred=pred)
            print(f"{rec['id']:40s} F1={rec['macro_f1']:.3f} UAR={rec['uar']:.3f} "
                  f"[{time.time() - t0:.0f}s]", flush=True)


def _cross_job(kind, mname, a, b, seed):
    d, y, groups, ds, _ = load()
    plan = cal.make_plan(groups, pool_size=CFG["pool_size"], protocol="A", seed=seed)
    split = [(np.where(ds == a)[0], np.where(ds == b)[0])]
    out = []
    for k in CFG["cross_corpus_k"]:
        idx, pred = tm.evaluate_calibrated(d[kind], y, groups, tm.make_models()[mname], k, plan,
                                           splits=split, seed=seed)
        rid = f"cross_{tm.DATASETS[a]}-{tm.DATASETS[b]}_{kind}_{mname}_A_k{k}_s{seed}"
        rec = dict(id=rid, train=tm.DATASETS[a], test=tm.DATASETS[b], features=kind,
                   classifier=mname, protocol="A", k=k, calib_seed=seed, n_eval=len(idx),
                   **metrics(y[idx], pred, ds[idx]))
        out.append((rec, idx, pred))
    return out


def part_cross(n_jobs):
    from joblib import Parallel, delayed
    done = done_ids("cross")
    jobs = [(kind, m, a, b, s) for kind in CFG["cross_corpus_features"] for m in CFG["classifiers"]
            for a, b in ((0, 1), (1, 0)) for s in CFG["calibration_seeds"]
            if f"cross_{tm.DATASETS[a]}-{tm.DATASETS[b]}_{kind}_{m}_A_k{CFG['cross_corpus_k'][-1]}_s{s}"
            not in done]
    print(f"{len(jobs)} cross-corpus jobs", flush=True)
    for res in Parallel(n_jobs=n_jobs, return_as="generator_unordered")(
            delayed(_cross_job)(*j) for j in jobs):
        for rec, idx, pred in res:
            rec["commit"] = commit()
            record("cross", rec, idx=idx, pred=pred)
            print(f"{rec['id']:50s} F1={rec['macro_f1']:.3f}", flush=True)


def _legacy_job(kind, mname, protocol, seed):
    d, y, groups, ds, neutral = load()
    plan = cal.make_plan(groups, pool_size=CFG["pool_size"], protocol=protocol, seed=seed,
                         neutral=neutral if protocol == "B" else None)
    ks = CFG["protocol_A_k"] if protocol == "A" else CFG["protocol_B_k"]
    idx = plan.eval_indices(np.where(np.isin(groups, eval_speakers(plan, ks, "all", groups, ds)))[0])
    X = tm.personalise_transductive(d[kind], groups)          # LEAKY on purpose (reference only)
    pred = tm.evaluate(X, y, groups, tm.make_models()[mname])[idx]
    rid = f"legacy_{kind}_{mname}_{protocol}_s{seed}"
    return dict(id=rid, features=kind, classifier=mname, protocol=protocol, calib_seed=seed,
                n_eval=len(idx), note="transductive personalise (leaky), common eval set",
                **metrics(y[idx], pred, ds[idx])), idx, pred


def part_legacy(n_jobs):
    """Leaky personal predictions don't depend on the calibration seed except via the eval set,
    so this is cheap: one CV per (features, classifier), rescored per eval set."""
    from joblib import Parallel, delayed
    done = done_ids("legacy")
    jobs = [(kind, m, p, s) for kind in CFG["features"] for m in CFG["classifiers"]
            for p in ("A", "B") for s in CFG["calibration_seeds"]
            if f"legacy_{kind}_{m}_{p}_s{s}" not in done]
    print(f"{len(jobs)} legacy jobs", flush=True)
    for rec, idx, pred in Parallel(n_jobs=n_jobs, return_as="generator_unordered")(
            delayed(_legacy_job)(*j) for j in jobs):
        rec["commit"] = commit()
        record("legacy", rec, idx=idx, pred=pred)
        print(f"{rec['id']:40s} F1={rec['macro_f1']:.3f}", flush=True)


def part_tgat():
    import tgat
    tgat.EPOCHS = CFG["tgat_epochs"]
    d, y, groups, ds, neutral = load()
    w = tgat.load_data()
    X, C, T = w["X"], w["C"], w["T"]
    assert (w["actor"] == groups).all() and (w["mood"] == y).all()
    seeds = tuple(CFG["tgat_model_seeds"])
    done = done_ids("tgat")
    t0 = time.time()
    for protocol, ks, rule in settings():
        for seed in CFG["calibration_seeds"]:
            plan = cal.make_plan(groups, pool_size=CFG["pool_size"], protocol=protocol, seed=seed,
                                 neutral=neutral if protocol == "B" else None)
            spk = eval_speakers(plan, ks, rule, groups, ds)
            for k in ks:
                tag = f"{protocol}{'-cremad' if rule == 'cremad' else ''}_k{k}_s{seed}"
                if f"tgat_{tag}" in done:
                    continue
                idx, g, ep = tgat.cv_tgat_calibrated(X, C, T, y, groups, k, plan, eval_speakers=spk,
                                                     seed=seed, neutral=neutral, seeds=seeds)
                s = np.zeros((len(y), 4))
                for tr, te in tm.folds(groups):
                    te_eval = np.intersect1d(te, idx)
                    if len(te_eval):
                        Xs, _ = tm.calibrate_split(d["both"], groups, tr, plan, k, seed, neutral)
                        s[te_eval] = tgat.svm_scores(Xs, y, tr, te_eval)
                s = s[idx]
                for name, p in (("TGAT", g), ("SVM", s), ("TGAT+SVM", (g + s) / 2)):
                    rec = dict(id=f"{name.lower().replace('+', '_')}_{tag}" if name != "TGAT" else f"tgat_{tag}",
                               model=name, protocol=protocol, eval_rule=rule, k=k, calib_seed=seed,
                               model_seeds=list(seeds), median_best_epoch=ep, n_eval=len(idx),
                               commit=commit(), **metrics(y[idx], p.argmax(1), ds[idx]))
                    record("tgat", rec, idx=idx, proba=p.astype(np.float32))
                    print(f"{rec['id']:32s} F1={rec['macro_f1']:.3f} UAR={rec['uar']:.3f} "
                          f"[{time.time() - t0:.0f}s]", flush=True)


# ---------- summary ----------

def _load(part):
    p = os.path.join(OUT, f"{part}.jsonl")
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def _ms(vals):
    v = np.array(vals, float)
    return f"{v.mean():.3f} ± {v.std(ddof=1):.3f}" if len(v) > 1 else f"{v.mean():.3f}"


def part_summary():
    from collections import defaultdict
    lines = ["# Phase 2 summary (generated by `research/phase2_run.py --part summary`)\n",
             "Mean ± SD over calibration seeds "
             f"{CFG['calibration_seeds']} (SD reflects calibration-draw variability on the same "
             "speakers; seeds are NOT independent samples). Every row of a block is scored on the "
             "same clips.\n"]
    metrics_cols = ("macro_f1", "uar", "weighted_f1", "accuracy", "macro_f1_ravdess", "macro_f1_cremad")

    def block(title, recs, keys, order):
        groups_ = defaultdict(list)
        for r in recs:
            groups_[tuple(r.get(k) for k in keys)].append(r)
        lines.append(f"\n## {title}\n")
        lines.append("| " + " | ".join(keys) + " | n_eval | Macro-F1 | UAR | Weighted-F1 | Accuracy | "
                     "F1 RAVDESS | F1 CREMA-D | seeds |")
        lines.append("|" + "---|" * (len(keys) + 8))
        for key in sorted(groups_, key=order):
            rs = groups_[key]
            cells = [_ms([r.get(m, np.nan) for r in rs]) for m in metrics_cols]
            lines.append("| " + " | ".join(str(k) for k in key) + f" | {rs[0]['n_eval']} | "
                         + " | ".join(cells) + f" | {len(rs)} |")

    cl = _load("classical")
    for protocol, rule, title in (("A", "all", "Classical, Protocol A (label-independent calibration)"),
                                  ("B", "all", "Classical, Protocol B (neutral-only calibration)"),
                                  ("B", "cremad", "Classical, Protocol B, CREMA-D speakers only")):
        recs = [r for r in cl if r["protocol"] == protocol and r["eval_rule"] == rule]
        if recs:
            block(title, recs, ("features", "classifier", "k"), lambda t: (t[0], t[1], t[2]))
    lg = _load("legacy")
    if lg:
        block("Historical leaky personalise() on the same evaluation sets (reference only)", lg,
              ("protocol", "features", "classifier"), lambda t: t)
    tg = _load("tgat")
    for protocol, rule in (("A", "all"), ("B", "all"), ("B", "cremad")):
        recs = [r for r in tg if r["protocol"] == protocol and r["eval_rule"] == rule]
        if recs:
            block(f"TGAT / SVM / fusion, Protocol {protocol}{' (CREMA-D only)' if rule == 'cremad' else ''}",
                  recs, ("model", "k"), lambda t: (t[0], t[1]))
    cr = _load("cross")
    if cr:
        block("Cross-corpus (Protocol A calibration on the target corpus)", cr,
              ("train", "test", "classifier", "k"), lambda t: t)

    # confusion matrices (summed over calibration seeds) for key systems
    lines.append("\n## Confusion matrices (rows true, cols predicted: calm, happy, sad, stressed; "
                 "summed over calibration seeds)\n")
    want = [("classical", lambda r: r["features"] == "both" and r["classifier"] == "SVM"
             and r["protocol"] == "A" and r["eval_rule"] == "all" and r["k"] in (0, 20)),
            ("tgat", lambda r: r["model"] == "TGAT+SVM" and r["protocol"] == "A" and r["k"] in (0, 20))]
    for part, f in want:
        sel = defaultdict(list)
        for r in _load(part):
            if f(r):
                sel[(r.get("features", r.get("model")), r.get("classifier", ""), r["k"])].append(r)
        for key, rs in sorted(sel.items()):
            cm = np.sum([r["confusion"] for r in rs], axis=0)
            lines.append(f"- {part} {key}: `{cm.tolist()}`")
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True,
                    choices=["classical", "cross", "legacy", "tgat", "summary"])
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    if a.part == "tgat":
        part_tgat()
    elif a.part == "summary":
        part_summary()
    else:
        {"classical": part_classical, "cross": part_cross, "legacy": part_legacy}[a.part](a.jobs)
