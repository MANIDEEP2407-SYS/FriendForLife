"""
Phase 6: within-corpus evaluation on the multilingual corpora (config: research/configs/phase6.json).

  --part svm      SVM on 'both' features, k grid x calibration seeds (+ all-clips k = 0)
  --part wavlm    frozen WavLM head (--models base_plus large), same grid
  --part summary  tables -> research/results/phase6/summary.md
Prerequisites: python multilingual.py --features <corpus>; python multilingual.py --wavlm <corpus> <tag>
"""

import argparse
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
import multilingual as ml  # noqa: E402
import phase2_run as p2  # noqa: E402
import train_mood as tm  # noqa: E402
import wavlm_ser as w  # noqa: E402

CFG = json.load(open(os.path.join(HERE, "configs", "phase6.json")))
P3CFG = json.load(open(os.path.join(HERE, "configs", "phase3.json")))
OUT = os.path.join(HERE, "results", "phase6")
assert tm.SHRINK == CFG["shrink_n0"]


def done_ids(part):
    p = os.path.join(OUT, f"{part}.jsonl")
    return {json.loads(l)["id"] for l in open(p)} if os.path.exists(p) else set()


def record(part, rec, **arrays):
    os.makedirs(os.path.join(OUT, "preds"), exist_ok=True)
    np.savez_compressed(os.path.join(OUT, "preds", rec["id"] + ".npz"), **arrays)
    with open(os.path.join(OUT, f"{part}.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")


def metrics(y, pred):
    m = tm.full_metrics(y, pred)
    return {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in m.items()}


def runs(corpus):
    """(run tag, plan kwargs, k, seed, all_clips)."""
    c = CFG["corpora"][corpus]
    out = [("all_k0", dict(pool_size=0), 0, 0, True)]
    for seed in CFG["calibration_seeds"]:
        for k in c["k"]:
            out.append((f"A_k{k}_s{seed}", dict(pool_size=c["pool_size"]), k, seed, False))
    return out


def eval_spk(plan, corpus, groups, all_clips):
    if all_clips:
        return list(np.unique(groups))
    return plan.feasible_speakers(max(CFG["corpora"][corpus]["k"]))


def _svm_job(corpus, tag, pk, k, seed, all_clips):
    d = ml.load(corpus)
    y, groups = d["mood"], d["actor"]
    plan = cal.make_plan(groups, protocol="A", seed=seed, **pk)
    spk = eval_spk(plan, corpus, groups, all_clips)
    t = time.time()
    idx, pred = tm.evaluate_calibrated(d["both"], y, groups, tm.make_models()["SVM"], k, plan,
                                       eval_speakers=spk, seed=seed)
    rec = dict(id=f"{corpus}_svm_{tag}", corpus=corpus, language=ml.LANG[corpus], model="SVM both",
               k=k, calib_seed=seed, all_clips=all_clips, pool_size=pk["pool_size"], n_eval=len(idx),
               n_speakers=len(spk), seconds=time.time() - t, commit=p2.commit(), **metrics(y[idx], pred))
    return rec, idx, pred


def part_svm(n_jobs):
    from joblib import Parallel, delayed
    done = done_ids("svm")
    todo = [(c, *r) for c in CFG["corpora"] for r in runs(c) if f"{c}_svm_{r[0]}" not in done]
    print(f"{len(todo)} SVM runs", flush=True)
    for rec, idx, pred in Parallel(n_jobs=n_jobs, return_as="generator_unordered")(
            delayed(_svm_job)(*j) for j in todo):
        record("svm", rec, idx=idx, pred=pred)
        print(f"{rec['id']:36s} F1={rec['macro_f1']:.3f} n={rec['n_eval']}", flush=True)


def part_wavlm(tags):
    w.HEAD.update({k: P3CFG["head"][k] for k in ("hidden", "dropout", "lr", "weight_decay", "batch",
                                                 "epochs", "label_smoothing")})
    seeds = tuple(CFG["model_seeds"])
    done = done_ids("wavlm")
    t0 = time.time()
    for tag in tags:
        for corpus in CFG["corpora"]:
            d = ml.load(corpus)
            y, groups = d["mood"], d["actor"]
            e = np.load(ml.wavlm_path(corpus, tag))
            assert (e["paths"] == d["paths"]).all()
            E = e["emb"]
            assert np.isfinite(E).all()
            for rtag, pk, k, seed, all_clips in runs(corpus):
                rid = f"{corpus}_wavlm-{tag}_{rtag}"
                if rid in done:
                    continue
                plan = cal.make_plan(groups, protocol="A", seed=seed, **pk)
                spk = eval_spk(plan, corpus, groups, all_clips)
                t = time.time()
                idx, p, ep, lw = w.cv_calibrated(E, y, groups, k, plan, eval_speakers=spk, seed=seed,
                                                 seeds=seeds)
                rec = dict(id=rid, corpus=corpus, language=ml.LANG[corpus], model=f"WavLM-{tag}", k=k,
                           calib_seed=seed, all_clips=all_clips, pool_size=pk["pool_size"],
                           n_eval=len(idx), n_speakers=len(spk), median_best_epoch=ep,
                           layer_weights=np.round(lw, 4).tolist(), seconds=time.time() - t,
                           commit=p2.commit(), **metrics(y[idx], p.argmax(1)))
                record("wavlm", rec, idx=idx, proba=p.astype(np.float32))
                print(f"{rid:44s} F1={rec['macro_f1']:.3f} [{time.time() - t0:.0f}s]", flush=True)


def part_summary():
    recs = []
    for part in ("svm", "wavlm"):
        p = os.path.join(OUT, f"{part}.jsonl")
        if os.path.exists(p):
            recs += [json.loads(l) for l in open(p)]
    L = ["# Phase 6 summary (generated by `research/phase6_run.py --part summary`)\n",
         "Within-corpus, speaker-independent GroupKFold(6), Protocol A k-shot calibration. Mean ± SD over "
         "calibration seeds (calibration-draw variability only). Rows within a corpus block share the "
         "same clips; `all clips` rows score every clip at k = 0.\n"]
    for corpus in CFG["corpora"]:
        rs = [r for r in recs if r["corpus"] == corpus]
        if not rs:
            continue
        L += [f"\n## {corpus} ({ml.LANG[corpus]})\n",
              "| model | setting | n_eval / speakers | Macro-F1 | UAR | Weighted-F1 | Accuracy | seeds |",
              "|---|---|---|---|---|---|---|---|"]
        g = defaultdict(list)
        for r in rs:
            g[(r["model"], "all clips, k=0" if r["all_clips"] else f"k={r['k']}")].append(r)
        order = lambda t: (t[0], -1 if t[1].startswith("all") else int(t[1][2:]))  # noqa: E731
        for key in sorted(g, key=order):
            x = g[key]
            L.append(f"| {key[0]} | {key[1]} | {x[0]['n_eval']} / {x[0]['n_speakers']} | "
                     + " | ".join(p2._ms([r[m] for r in x]) for m in ("macro_f1", "uar", "weighted_f1", "accuracy"))
                     + f" | {len(x)} |")
        cms = [(r["model"], r["confusion"]) for r in rs if r["all_clips"]]
        for m, cm in sorted(cms):
            L.append(f"\n- confusion, {m}, all clips k=0 (rows true; calm, happy, sad, stressed): `{cm}`")
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


# ---------- Step 6.2: confirmatory mean-shrinkage test ----------

CONF = CFG["confirmatory_mean_shrinkage"]


def _conf_svm_job(corpus, k, seed):
    d = ml.load(corpus)
    y, groups = d["mood"], d["actor"]
    c = CFG["corpora"][corpus]
    plan = cal.make_plan(groups, protocol="A", seed=seed, pool_size=c["pool_size"])
    spk = eval_spk(plan, corpus, groups, False)
    idx, pred = tm.evaluate_calibrated(d["both"], y, groups, tm.make_models()["SVM"], k, plan,
                                       eval_speakers=spk, seed=seed, mean_shrink=CONF["m0"])
    ref = np.load(os.path.join(OUT, "preds", f"{corpus}_svm_A_k{k}_s{seed}.npz"))["idx"]
    assert np.array_equal(ref, idx)
    rec = dict(id=f"{corpus}_svm_A_k{k}_s{seed}_m0-5", corpus=corpus, model="SVM both", k=k,
               calib_seed=seed, mean_shrink=CONF["m0"], n_eval=len(idx), commit=p2.commit(),
               **metrics(y[idx], pred))
    return rec, idx, pred


def part_confirm(n_jobs):
    from joblib import Parallel, delayed
    done = done_ids("confirm")
    todo = [(c, k, s) for c, ks in CONF["k"].items() for k in ks for s in CFG["calibration_seeds"]
            if f"{c}_svm_A_k{k}_s{s}_m0-5" not in done]
    for rec, idx, pred in Parallel(n_jobs=n_jobs, return_as="generator_unordered")(
            delayed(_conf_svm_job)(*j) for j in todo):
        record("confirm", rec, idx=idx, pred=pred)
        print(f"{rec['id']:40s} F1={rec['macro_f1']:.3f}", flush=True)
    w.HEAD.update({k: P3CFG["head"][k] for k in ("hidden", "dropout", "lr", "weight_decay", "batch",
                                                 "epochs", "label_smoothing")})
    for corpus, ks in CONF["k"].items():
        d = ml.load(corpus)
        y, groups = d["mood"], d["actor"]
        E = np.load(ml.wavlm_path(corpus, "base_plus"))["emb"]
        for seed in CFG["calibration_seeds"]:
            plan = cal.make_plan(groups, protocol="A", seed=seed, pool_size=CFG["corpora"][corpus]["pool_size"])
            spk = eval_spk(plan, corpus, groups, False)
            for k in ks:
                rid = f"{corpus}_wavlm-base_plus_A_k{k}_s{seed}_m0-5"
                if rid in done:
                    continue
                idx, p, ep, lw = w.cv_calibrated(E, y, groups, k, plan, eval_speakers=spk, seed=seed,
                                                 seeds=tuple(CFG["model_seeds"]), mean_shrink=CONF["m0"])
                ref = np.load(os.path.join(OUT, "preds", f"{corpus}_wavlm-base_plus_A_k{k}_s{seed}.npz"))["idx"]
                assert np.array_equal(ref, idx)
                rec = dict(id=rid, corpus=corpus, model="WavLM-base_plus", k=k, calib_seed=seed,
                           mean_shrink=CONF["m0"], n_eval=len(idx), median_best_epoch=ep,
                           commit=p2.commit(), **metrics(y[idx], p.argmax(1)))
                record("confirm", rec, idx=idx, proba=p.astype(np.float32))
                print(f"{rid:48s} F1={rec['macro_f1']:.3f}", flush=True)


def part_confirm_stats():
    import phase5_stats as st
    st.PRED["phase6"] = os.path.join(OUT, "preds")
    rng = np.random.default_rng(2026)
    rows = []
    for corpus, ks in CONF["k"].items():
        d = ml.load(corpus)
        y, groups = d["mood"], d["actor"]
        ds = np.zeros(len(y), int)
        for sysid in ("svm", "wavlm-base_plus"):
            for k in ks:
                r = st.compare(y, groups, ds, f"phase6:{corpus}_{sysid}_A_k{k}_s{{s}}_m0-5",
                               f"phase6:{corpus}_{sysid}_A_k{k}_s{{s}}", CFG["calibration_seeds"], rng,
                               2000, 5000)
                r.update(corpus=corpus, system=sysid, k=k, h1=(k == ks[0]), h2=(k == ks[-1]))
                rows.append(r)
    h1 = [r for r in rows if r["h1"]]
    for r, a in zip(h1, st.holm(np.array([r["p_perm"] for r in h1]))):
        r["p_holm_h1"] = float(a)
    L = ["# Step 6.2 confirmatory test: mean shrinkage m0 = 5 vs m0 = 0 (pre-registered in configs/phase6.json)\n",
         "Paired on identical clips and calibration draws; speaker-level bootstrap CI (2000) and permutation p (5000).\n",
         "| corpus | system | k | macro-F1 m0=0 | macro-F1 m0=5 | Δ [95% CI] | p | p Holm (H1) | role |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        role = "H1" if r["h1"] else ("H2" if r["h2"] else "")
        L.append(f"| {r['corpus']} | {r['system']} | {r['k']} | {r['f1_b']:.3f} | {r['f1_a']:.3f} | "
                 f"{r['delta']:+.3f} [{r['ci_delta'][0]:+.3f}, {r['ci_delta'][1]:+.3f}] | {r['p_perm']:.4f} | "
                 f"{r.get('p_holm_h1', float('nan')):.4f} | {role} |")
    open(os.path.join(OUT, "confirm.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(rows, open(os.path.join(OUT, "confirm_stats.json"), "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["svm", "wavlm", "summary", "confirm", "confirm_stats"])
    ap.add_argument("--models", nargs="+", default=["base_plus", "large"])
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    {"svm": lambda: part_svm(a.jobs), "wavlm": lambda: part_wavlm(a.models),
     "summary": part_summary, "confirm": lambda: part_confirm(a.jobs),
     "confirm_stats": part_confirm_stats}[a.part]()
