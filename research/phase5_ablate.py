"""
Phase 5b: ablations (grid fixed in research/configs/phase5.json before any result).

  --part svm     SVM on 'both': variance shrinkage n0, mean shrinkage m0, fold partition
  --part wavlm   WavLM Base+ head: n0, m0, layer mode, pooling, fold partition
Protocol A, calibration seeds 0-2, same plans and scored clips as Phase 2/3 (asserted).
Records: research/results/phase5/ablations.jsonl (+ preds/). Resumable.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import calibration as cal  # noqa: E402
import phase3_run as p3  # noqa: E402
import train_mood as tm  # noqa: E402
import wavlm_ser as w  # noqa: E402

p2 = p3.p2
CFG = json.load(open(os.path.join(HERE, "configs", "phase5.json")))
AB = CFG["ablations"]
OUT = os.path.join(HERE, "results", "phase5")
PART = "ablations"


def done_ids():
    p = os.path.join(OUT, f"{PART}.jsonl")
    return {json.loads(l)["id"] for l in open(p)} if os.path.exists(p) else set()


def record(rec, **arrays):
    os.makedirs(os.path.join(OUT, "preds"), exist_ok=True)
    np.savez_compressed(os.path.join(OUT, "preds", rec["id"] + ".npz"), **arrays)
    with open(os.path.join(OUT, f"{PART}.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")


def partition(groups, v):
    from sklearn.model_selection import GroupKFold
    return list(GroupKFold(n_splits=6, shuffle=True, random_state=v).split(groups, groups, groups))


def jobs(system):
    """(ablation, value, k, kwargs) for one system."""
    out = []
    for v in AB["variance_shrinkage_n0"]["values"]:
        out += [("n0", v, k, dict(shrink=float(v))) for k in AB["variance_shrinkage_n0"]["k"]]
    for v in AB["mean_shrinkage_m0"]["values"]:
        out += [("m0", v, k, dict(mean_shrink=float(v))) for k in AB["mean_shrinkage_m0"]["k"]]
    for v in AB["fold_partition"]["values"]:
        out += [("partition", v, k, dict(partition=v)) for k in AB["fold_partition"]["k"]]
    if system == "wavlm":
        for v in AB["wavlm_layer_mode"]["values"]:
            out += [("layer", v, k, dict(layer_mode=v)) for k in AB["wavlm_layer_mode"]["k"]]
        for v in AB["wavlm_pooling"]["values"]:
            out += [("pooling", v, k, dict(pooling=v)) for k in AB["wavlm_pooling"]["k"]]
    return out


def _setup(seed):
    d, y, groups, ds, _ = p2.load()
    plan = cal.make_plan(groups, pool_size=p3.CFG["pool_size"], protocol="A", seed=seed)
    spk = p2.eval_speakers(plan, p3.CFG["protocol_A_k"], "all", groups, ds)
    return d, y, groups, ds, plan, spk


def _svm_job(abl, v, k, kw, seed):
    d, y, groups, ds, plan, spk = _setup(seed)
    kw = dict(kw)
    splits = partition(groups, kw.pop("partition")) if "partition" in kw else None
    t = time.time()
    idx, pred = tm.evaluate_calibrated(d["both"], y, groups, tm.make_models()["SVM"], k, plan,
                                       splits=splits, eval_speakers=spk, seed=seed, **kw)
    ref = np.load(os.path.join(p3.P2, "preds", f"cv_both_SVM_A_k{k}_s{seed}.npz"))["idx"]
    assert np.array_equal(ref, idx)
    rec = dict(id=f"abl_svm_{abl}-{v}_A_k{k}_s{seed}", system="SVM both", ablation=abl, value=v, k=k,
               calib_seed=seed, n_eval=len(idx), seconds=time.time() - t, commit=p2.commit(),
               **p2.metrics(y[idx], pred, ds[idx]))
    return rec, idx, pred


def part_svm(n_jobs):
    from joblib import Parallel, delayed
    done = done_ids()
    todo = [(a, v, k, kw, s) for a, v, k, kw in jobs("svm") for s in CFG["calibration_seeds"]
            if f"abl_svm_{a}-{v}_A_k{k}_s{s}" not in done]
    print(f"{len(todo)} SVM ablation runs", flush=True)
    for rec, idx, pred in Parallel(n_jobs=n_jobs, return_as="generator_unordered")(
            delayed(_svm_job)(*j) for j in todo):
        record(rec, idx=idx, pred=pred)
        print(f"{rec['id']:40s} F1={rec['macro_f1']:.3f}", flush=True)


def part_wavlm():
    w.HEAD.update({k: p3.CFG["head"][k] for k in ("hidden", "dropout", "lr", "weight_decay", "batch",
                                                  "epochs", "label_smoothing")})
    seeds = tuple(p3.CFG["model_seeds"])
    done = done_ids()
    d, y, groups, ds, _ = p2.load()
    E = p3.load_emb("base_plus", d)
    H = E.shape[2] // 2
    t0 = time.time()
    for a, v, k, kw in jobs("wavlm"):
        for seed in CFG["calibration_seeds"]:
            rid = f"abl_wavlm-base_plus_{a}-{v}_A_k{k}_s{seed}"
            if rid in done:
                continue
            _, _, _, _, plan, spk = _setup(seed)
            kw2 = dict(kw)
            splits = partition(groups, kw2.pop("partition")) if "partition" in kw2 else None
            Ex = E[:, :, :H] if kw2.pop("pooling", None) == "mean" else E
            w.HEAD["layer_mode"] = kw2.pop("layer_mode", "learned")
            try:
                t = time.time()
                idx, p, ep, lw = w.cv_calibrated(Ex, y, groups, k, plan, splits=splits, eval_speakers=spk,
                                                 seed=seed, seeds=seeds, **kw2)
            finally:
                w.HEAD["layer_mode"] = "learned"
            ref = np.load(os.path.join(p3.OUT, "preds", f"wavlm-base_plus_A_k{k}_s{seed}.npz"))["idx"]
            assert np.array_equal(ref, idx)
            rec = dict(id=rid, system="WavLM Base+", ablation=a, value=v, k=k, calib_seed=seed,
                       n_eval=len(idx), median_best_epoch=ep, layer_weights=np.round(lw, 4).tolist(),
                       seconds=time.time() - t, commit=p2.commit(), **p2.metrics(y[idx], p.argmax(1), ds[idx]))
            record(rec, idx=idx, proba=p.astype(np.float32))
            print(f"{rid:48s} F1={rec['macro_f1']:.3f} [{time.time() - t0:.0f}s]", flush=True)


def part_summary():
    from collections import defaultdict
    recs = [json.loads(l) for l in open(os.path.join(OUT, f"{PART}.jsonl"))]
    base = {}
    for r in (json.loads(l) for l in open(os.path.join(p3.P2, "classical.jsonl"))):
        if r["features"] == "both" and r["classifier"] == "SVM" and r["protocol"] == "A" and r["eval_rule"] == "all":
            base[("SVM both", r["k"], r["calib_seed"])] = r["macro_f1"]
    for r in (json.loads(l) for l in open(os.path.join(p3.OUT, "cv.jsonl"))):
        if r["model"] == "WavLM-base_plus" and r["protocol"] == "A" and r["eval_rule"] == "all":
            base[("WavLM Base+", r["k"], r["calib_seed"])] = r["macro_f1"]
    rows = defaultdict(list)
    for r in recs:
        rows[(r["system"], r["ablation"], str(r["value"]), r["k"])].append(r)
    L = ["# Phase 5 ablations (generated by `research/phase5_ablate.py --part summary`)\n",
         "Protocol A, same clips as Phase 2/3. Macro-F1 mean ± SD over calibration seeds; Δ is paired "
         "against the reported baseline configuration (same seed, same clips).\n",
         "Baselines: n0 = 5, m0 = 0 (no mean shrinkage), learned layer weights, mean+std pooling, "
         "GroupKFold(6) without shuffle.\n",
         "| system | ablation | value | k | baseline macro-F1 | ablated macro-F1 | Δ | seeds |",
         "|---|---|---|---|---|---|---|---|"]
    for key in sorted(rows, key=lambda t: (t[0], t[1], t[2], t[3])):
        rs = rows[key]
        b = [base[(key[0], key[3], r["calib_seed"])] for r in rs]
        a = [r["macro_f1"] for r in rs]
        L.append(f"| {key[0]} | {key[1]} | {key[2]} | {key[3]} | {p2._ms(b)} | {p2._ms(a)} | "
                 f"{p2._ms(np.array(a) - np.array(b))} | {len(rs)} |")
    open(os.path.join(OUT, "ablations.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["svm", "wavlm", "summary"])
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    {"svm": lambda: part_svm(a.jobs), "wavlm": part_wavlm, "summary": part_summary}[a.part]()
