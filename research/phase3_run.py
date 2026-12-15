"""
Phase 3: frozen WavLM baseline (configuration: research/configs/phase3.json).

Parts (records in research/results/phase3/<part>.jsonl, per-run probabilities in preds/):
  cv        WavLM head x checkpoint x Protocol A/B/B-CREMA x k x calibration seed (6-fold CV)
  cross     train on one corpus, test on the other, Protocol A k grid
  summary   tables + paired differences against Phase 2 on identical clips -> summary.md

Embeddings must exist first:  python wavlm_ser.py --extract base_plus|large
Each run asserts that its scored clips equal those of the matching Phase 2 run.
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
sys.path.insert(0, HERE)

import calibration as cal  # noqa: E402
import phase2_run as p2  # noqa: E402
import train_mood as tm  # noqa: E402
import wavlm_ser as w  # noqa: E402

CFG = json.load(open(os.environ.get("PHASE3_CFG", os.path.join(HERE, "configs", "phase3.json"))))
OUT = os.environ.get("PHASE3_OUT", os.path.join(HERE, "results", "phase3"))
P2 = os.path.join(HERE, "results", "phase2")
assert tm.SHRINK == CFG["shrink_n0"]
for key in ("pool_size", "calibration_seeds", "protocol_A_k", "protocol_B_k",
            "protocol_B_cremad_only_k", "cross_corpus_k"):
    assert CFG[key] == p2.CFG[key], f"{key} differs from Phase 2: results would not be paired"


def done_ids(part):
    p = os.path.join(OUT, f"{part}.jsonl")
    return {json.loads(l)["id"] for l in open(p)} if os.path.exists(p) else set()


def record(part, rec, **arrays):
    os.makedirs(os.path.join(OUT, "preds"), exist_ok=True)
    np.savez_compressed(os.path.join(OUT, "preds", rec["id"] + ".npz"), **arrays)
    with open(os.path.join(OUT, f"{part}.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")


def phase2_idx(rid):
    p = os.path.join(P2, "preds", rid + ".npz")
    return np.load(p)["idx"] if os.path.exists(p) else None


def load_emb(tag, d):
    E, paths = w.load_embeddings(tag)
    assert (paths == d["paths"]).all(), "embedding cache order differs from features_all.npz"
    assert np.isfinite(E).all()
    return E


def part_cv(tags):
    d, y, groups, ds, neutral = p2.load()
    done = done_ids("cv")
    w.HEAD.update({k: CFG["head"][k] for k in ("hidden", "dropout", "lr", "weight_decay", "batch",
                                               "epochs", "label_smoothing")})
    seeds = tuple(CFG["model_seeds"])
    t0 = time.time()
    for tag in tags:
        E = load_emb(tag, d)
        for protocol, ks, rule in p2.settings():
            for seed in CFG["calibration_seeds"]:
                plan = cal.make_plan(groups, pool_size=CFG["pool_size"], protocol=protocol,
                                     seed=seed, neutral=neutral if protocol == "B" else None)
                spk = p2.eval_speakers(plan, ks, rule, groups, ds)
                for k in ks:
                    tag2 = f"{protocol}{'-cremad' if rule == 'cremad' else ''}_k{k}_s{seed}"
                    rid = f"wavlm-{tag}_{tag2}"
                    if rid in done:
                        continue
                    t = time.time()
                    idx, p, ep, lw = w.cv_calibrated(E, y, groups, k, plan, eval_speakers=spk,
                                                     seed=seed, neutral=neutral, seeds=seeds)
                    ref = phase2_idx(f"cv_both_SVM_{tag2}")
                    assert ref is None or np.array_equal(ref, idx), f"{rid}: clips differ from Phase 2"
                    rec = dict(id=rid, model=f"WavLM-{tag}", checkpoint=CFG["checkpoints"][tag],
                               protocol=protocol, eval_rule=rule, k=k, calib_seed=seed,
                               model_seeds=list(seeds), median_best_epoch=ep, n_eval=len(idx),
                               layer_weights=np.round(lw, 4).tolist(), paired_with_phase2=ref is not None,
                               seconds=time.time() - t, commit=p2.commit(),
                               **p2.metrics(y[idx], p.argmax(1), ds[idx]))
                    record("cv", rec, idx=idx, proba=p.astype(np.float32))
                    print(f"{rid:34s} F1={rec['macro_f1']:.3f} UAR={rec['uar']:.3f} ep={ep} "
                          f"[{time.time() - t0:.0f}s]", flush=True)
        del E


def part_cross(tags):
    d, y, groups, ds, _ = p2.load()
    done = done_ids("cross")
    w.HEAD.update({k: CFG["head"][k] for k in ("hidden", "dropout", "lr", "weight_decay", "batch",
                                               "epochs", "label_smoothing")})
    seeds = tuple(CFG["model_seeds"])
    for tag in tags:
        E = load_emb(tag, d)
        for a, b in ((0, 1), (1, 0)):
            split = [(np.where(ds == a)[0], np.where(ds == b)[0])]
            for seed in CFG["calibration_seeds"]:
                plan = cal.make_plan(groups, pool_size=CFG["pool_size"], protocol="A", seed=seed)
                for k in CFG["cross_corpus_k"]:
                    name = f"{tm.DATASETS[a]}-{tm.DATASETS[b]}"
                    rid = f"cross_{name}_wavlm-{tag}_A_k{k}_s{seed}"
                    if rid in done:
                        continue
                    idx, p, ep, lw = w.cv_calibrated(E, y, groups, k, plan, splits=split,
                                                     seed=seed, seeds=seeds)
                    ref = phase2_idx(f"cross_{name}_both_SVM_A_k{k}_s{seed}")
                    assert ref is None or np.array_equal(ref, idx), f"{rid}: clips differ from Phase 2"
                    rec = dict(id=rid, train=tm.DATASETS[a], test=tm.DATASETS[b], model=f"WavLM-{tag}",
                               protocol="A", k=k, calib_seed=seed, median_best_epoch=ep,
                               n_eval=len(idx), layer_weights=np.round(lw, 4).tolist(),
                               paired_with_phase2=ref is not None, commit=p2.commit(),
                               **p2.metrics(y[idx], p.argmax(1), ds[idx]))
                    record("cross", rec, idx=idx, proba=p.astype(np.float32))
                    print(f"{rid:44s} F1={rec['macro_f1']:.3f}", flush=True)
        del E


# ---------- summary ----------

def _load(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


def part_summary():
    from collections import defaultdict
    ms = p2._ms
    cols = ("macro_f1", "uar", "weighted_f1", "accuracy", "macro_f1_ravdess", "macro_f1_cremad")
    L = ["# Phase 3 summary (generated by `research/phase3_run.py --part summary`)\n",
         f"Frozen WavLM + learned layer weighting + MLP head. Mean ± SD over calibration seeds "
         f"{CFG['calibration_seeds']} (calibration-draw variability only, not independent samples). "
         "Every row of a block is scored on the same clips as the Phase 2 references.\n"]
    cv = _load(os.path.join(OUT, "cv.jsonl"))
    cl = {r["id"]: r for r in _load(os.path.join(P2, "classical.jsonl"))}
    tg = {r["id"]: r for r in _load(os.path.join(P2, "tgat.jsonl"))}

    def head():
        L.append("| model | k | n_eval | Macro-F1 | UAR | Weighted-F1 | Accuracy | F1 RAVDESS | "
                 "F1 CREMA-D | seeds |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")

    for protocol, rule in (("A", "all"), ("B", "all"), ("B", "cremad")):
        sub = f"{protocol}{'-cremad' if rule == 'cremad' else ''}"
        recs = [r for r in cv if r["protocol"] == protocol and r["eval_rule"] == rule]
        if not recs:
            continue
        rows = defaultdict(list)
        for r in recs:
            rows[(r["model"], r["k"])].append(r)
            for name, src, rid in (("SVM both (Phase 2)", cl, f"cv_both_SVM_{sub}_k{r['k']}_s{r['calib_seed']}"),
                                   ("TGAT+SVM (Phase 2)", tg, f"tgat_svm_{sub}_k{r['k']}_s{r['calib_seed']}")):
                if rid in src and src[rid] not in rows[(name, r["k"])]:
                    rows[(name, r["k"])].append(src[rid])
        L.append(f"\n## Protocol {sub}\n")
        head()
        for key in sorted(rows, key=lambda t: (t[0], t[1])):
            rs = rows[key]
            L.append(f"| {key[0]} | {key[1]} | {rs[0]['n_eval']} | "
                     + " | ".join(ms([r.get(c, np.nan) for r in rs]) for c in cols) + f" | {len(rs)} |")
        # paired differences (same clips, same calibration draw)
        L.append(f"\nPaired macro-F1 difference, WavLM minus reference (mean ± SD over seeds), Protocol {sub}:\n")
        L.append("| model | reference | k | Δ macro-F1 |")
        L.append("|---|---|---|---|")
        for r_key in sorted({(r["model"], r["k"]) for r in recs}):
            mine = {r["calib_seed"]: r for r in recs if (r["model"], r["k"]) == r_key}
            for name, src, pre in (("SVM both", cl, "cv_both_SVM"), ("TGAT+SVM", tg, "tgat_svm")):
                dlt = [mine[s]["macro_f1"] - src[f"{pre}_{sub}_k{r_key[1]}_s{s}"]["macro_f1"]
                       for s in mine if f"{pre}_{sub}_k{r_key[1]}_s{s}" in src]
                if dlt:
                    L.append(f"| {r_key[0]} | {name} | {r_key[1]} | {ms(dlt)} |")

    cr = _load(os.path.join(OUT, "cross.jsonl"))
    if cr:
        p2c = {r["id"]: r for r in _load(os.path.join(P2, "cross.jsonl"))}
        rows = defaultdict(list)
        for r in cr:
            rows[(r["train"], r["test"], r["model"], r["k"])].append(r)
            rid = f"cross_{r['train']}-{r['test']}_both_SVM_A_k{r['k']}_s{r['calib_seed']}"
            if rid in p2c and p2c[rid] not in rows[(r["train"], r["test"], "SVM both (Phase 2)", r["k"])]:
                rows[(r["train"], r["test"], "SVM both (Phase 2)", r["k"])].append(p2c[rid])
        L.append("\n## Cross-corpus (Protocol A calibration on the target corpus)\n")
        L.append("| train | test | model | k | n_eval | Macro-F1 | UAR | Weighted-F1 | Accuracy | "
                 "F1 RAVDESS | F1 CREMA-D | seeds |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for key in sorted(rows):
            rs = rows[key]
            L.append("| " + " | ".join(str(x) for x in key) + f" | {rs[0]['n_eval']} | "
                     + " | ".join(ms([r.get(c, np.nan) for r in rs]) for c in cols) + f" | {len(rs)} |")

    L.append("\n## Learned layer weights (Protocol A, mean over folds, model seeds and calibration seeds)\n")
    for model in sorted({r["model"] for r in cv}):
        for k in (0, 20):
            lw = [r["layer_weights"] for r in cv if r["model"] == model and r["protocol"] == "A"
                  and r["eval_rule"] == "all" and r["k"] == k]
            if lw:
                m = np.mean(lw, 0)
                L.append(f"- {model}, k={k}: argmax layer {int(m.argmax())}; weights "
                         f"`{np.round(m, 3).tolist()}`")
    L.append("\n## Confusion matrices (Protocol A, summed over calibration seeds; rows true, cols "
             "predicted: calm, happy, sad, stressed)\n")
    for model in sorted({r["model"] for r in cv}):
        for k in (0, 20):
            rs = [r for r in cv if r["model"] == model and r["protocol"] == "A"
                  and r["eval_rule"] == "all" and r["k"] == k]
            if rs:
                L.append(f"- {model}, k={k}: `{np.sum([r['confusion'] for r in rs], 0).tolist()}`")
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["cv", "cross", "summary"])
    ap.add_argument("--models", nargs="+", default=sorted(CFG["checkpoints"]),
                    choices=sorted(CFG["checkpoints"]))
    a = ap.parse_args()
    {"cv": lambda: part_cv(a.models), "cross": lambda: part_cross(a.models),
     "summary": part_summary}[a.part]()
