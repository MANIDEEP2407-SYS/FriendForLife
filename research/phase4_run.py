"""
Phase 4: WavLM + graph fusion (configuration: research/configs/phase4.json).

Parts (records in research/results/phase4/<part>.jsonl, probabilities in preds/):
  late        unweighted probability averaging of saved Phase 3 WavLM and Phase 2 TGAT/SVM
              outputs on identical clips (CV grids); no training
  late_cross  WavLM + SVM(both) late fusion for cross-corpus (SVM probabilities recomputed
              with the Phase 2 calibration/SVM functions)
  early       WavLM head with the calibrated 'both' features concatenated (CV grids)
  early_cross early fusion, cross-corpus
  summary     tables and paired differences against WavLM alone -> summary.md
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import calibration as cal  # noqa: E402
import phase3_run as p3  # noqa: E402
import train_mood as tm  # noqa: E402
import wavlm_ser as w  # noqa: E402

p2 = p3.p2
CFG = json.load(open(os.path.join(HERE, "configs", "phase4.json")))
OUT = os.path.join(HERE, "results", "phase4")
P2P, P3P = os.path.join(p3.P2, "preds"), os.path.join(p3.OUT, "preds")
for key in ("calibration_seeds", "protocol_A_k", "protocol_B_k", "protocol_B_cremad_only_k",
            "cross_corpus_k"):
    assert CFG[key] == p2.CFG[key] == p3.CFG[key], f"{key} differs between phases"


def done_ids(part):
    p = os.path.join(OUT, f"{part}.jsonl")
    return {json.loads(l)["id"] for l in open(p)} if os.path.exists(p) else set()


def record(part, rec, **arrays):
    os.makedirs(os.path.join(OUT, "preds"), exist_ok=True)
    np.savez_compressed(os.path.join(OUT, "preds", rec["id"] + ".npz"), **arrays)
    with open(os.path.join(OUT, f"{part}.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")


def _npz(folder, rid):
    d = np.load(os.path.join(folder, rid + ".npz"))
    return d["idx"], d["proba"]


def grid():
    for protocol, ks, rule in p2.settings():
        for seed in CFG["calibration_seeds"]:
            for k in ks:
                yield protocol, rule, seed, k, f"{protocol}{'-cremad' if rule == 'cremad' else ''}_k{k}_s{seed}"


def part_late():
    d, y, groups, ds, _ = p2.load()
    done = done_ids("late")
    for tag in CFG["late_fusion"]["checkpoints"]:
        for protocol, rule, seed, k, t2 in grid():
            iw, pw = _npz(P3P, f"wavlm-{tag}_{t2}")
            it, pt = _npz(P2P, f"tgat_{t2}")
            is_, ps = _npz(P2P, f"svm_{t2}")
            assert np.array_equal(iw, it) and np.array_equal(iw, is_), f"{t2}: clips differ"
            src = {"wavlm": pw, "tgat": pt, "svm": ps}
            for name, parts in CFG["late_fusion"]["systems"].items():
                rid = f"late_{name.lower().replace('+', '_')}-{tag}_{t2}"
                if rid in done:
                    continue
                p = np.mean([src[s] for s in parts], 0)
                rec = dict(id=rid, model=f"{name} ({tag})", system=name, checkpoint=tag, fusion="late",
                           protocol=protocol, eval_rule=rule, k=k, calib_seed=seed, n_eval=len(iw),
                           commit=p2.commit(), **p2.metrics(y[iw], p.argmax(1), ds[iw]))
                record("late", rec, idx=iw, proba=p.astype(np.float32))
        print(f"late fusion {tag} done", flush=True)


def part_late_cross():
    import tgat
    d, y, groups, ds, _ = p2.load()
    done = done_ids("late_cross")
    for a, b in ((0, 1), (1, 0)):
        tr = np.where(ds == a)[0]
        name = f"{tm.DATASETS[a]}-{tm.DATASETS[b]}"
        for seed in CFG["calibration_seeds"]:
            plan = cal.make_plan(groups, pool_size=p3.CFG["pool_size"], protocol="A", seed=seed)
            for k in CFG["cross_corpus_k"]:
                svm = None
                for tag in CFG["late_fusion"]["checkpoints"]:
                    rid = f"late_cross_{name}_wavlm_svm-{tag}_A_k{k}_s{seed}"
                    if rid in done:
                        continue
                    iw, pw = _npz(P3P, f"cross_{name}_wavlm-{tag}_A_k{k}_s{seed}")
                    if svm is None:
                        Xs, _ = tm.calibrate_split(d["both"], groups, tr, plan, k, seed)
                        svm = (iw, tgat.svm_scores(Xs, y, tr, iw))
                    assert np.array_equal(svm[0], iw)
                    p = (pw + svm[1]) / 2
                    rec = dict(id=rid, train=tm.DATASETS[a], test=tm.DATASETS[b],
                               model=f"WavLM+SVM ({tag})", system="WavLM+SVM", checkpoint=tag,
                               fusion="late", protocol="A", k=k, calib_seed=seed, n_eval=len(iw),
                               commit=p2.commit(), **p2.metrics(y[iw], p.argmax(1), ds[iw]))
                    record("late_cross", rec, idx=iw, proba=p.astype(np.float32))
                    print(f"{rid:52s} F1={rec['macro_f1']:.3f}", flush=True)


def _head_cfg():
    w.HEAD.update({k: p3.CFG["head"][k] for k in ("hidden", "dropout", "lr", "weight_decay",
                                                  "batch", "epochs", "label_smoothing")})
    return tuple(CFG["early_fusion"]["model_seeds"])


def part_early(tags):
    d, y, groups, ds, neutral = p2.load()
    extra = d[CFG["early_fusion"]["extra_features"]]
    seeds = _head_cfg()
    done = done_ids("early")
    t0 = time.time()
    for tag in tags:
        E = p3.load_emb(tag, d)
        for protocol, ks, rule in p2.settings():
            for seed in CFG["calibration_seeds"]:
                plan = cal.make_plan(groups, pool_size=p3.CFG["pool_size"], protocol=protocol,
                                     seed=seed, neutral=neutral if protocol == "B" else None)
                spk = p2.eval_speakers(plan, ks, rule, groups, ds)
                for k in ks:
                    t2 = f"{protocol}{'-cremad' if rule == 'cremad' else ''}_k{k}_s{seed}"
                    rid = f"early-{tag}_{t2}"
                    if rid in done:
                        continue
                    t = time.time()
                    idx, p, ep, lw = w.cv_calibrated(E, y, groups, k, plan, eval_speakers=spk, seed=seed,
                                                     neutral=neutral, seeds=seeds, extra=extra)
                    assert np.array_equal(idx, _npz(P3P, f"wavlm-{tag}_{t2}")[0]), f"{rid}: clips differ"
                    rec = dict(id=rid, model=f"Early WavLM‖both ({tag})", system="Early fusion",
                               checkpoint=tag, fusion="early", protocol=protocol, eval_rule=rule, k=k,
                               calib_seed=seed, model_seeds=list(seeds), median_best_epoch=ep,
                               n_eval=len(idx), layer_weights=np.round(lw, 4).tolist(),
                               seconds=time.time() - t, commit=p2.commit(),
                               **p2.metrics(y[idx], p.argmax(1), ds[idx]))
                    record("early", rec, idx=idx, proba=p.astype(np.float32))
                    print(f"{rid:34s} F1={rec['macro_f1']:.3f} [{time.time() - t0:.0f}s]", flush=True)
        del E


def part_early_cross(tags):
    d, y, groups, ds, _ = p2.load()
    extra = d[CFG["early_fusion"]["extra_features"]]
    seeds = _head_cfg()
    done = done_ids("early_cross")
    for tag in tags:
        E = p3.load_emb(tag, d)
        for a, b in ((0, 1), (1, 0)):
            split = [(np.where(ds == a)[0], np.where(ds == b)[0])]
            name = f"{tm.DATASETS[a]}-{tm.DATASETS[b]}"
            for seed in CFG["calibration_seeds"]:
                plan = cal.make_plan(groups, pool_size=p3.CFG["pool_size"], protocol="A", seed=seed)
                for k in CFG["cross_corpus_k"]:
                    rid = f"early_cross_{name}-{tag}_A_k{k}_s{seed}"
                    if rid in done:
                        continue
                    idx, p, ep, lw = w.cv_calibrated(E, y, groups, k, plan, splits=split, seed=seed,
                                                     seeds=seeds, extra=extra)
                    assert np.array_equal(idx, _npz(P3P, f"cross_{name}_wavlm-{tag}_A_k{k}_s{seed}")[0])
                    rec = dict(id=rid, train=tm.DATASETS[a], test=tm.DATASETS[b],
                               model=f"Early WavLM‖both ({tag})", system="Early fusion", checkpoint=tag,
                               fusion="early", protocol="A", k=k, calib_seed=seed, median_best_epoch=ep,
                               n_eval=len(idx), layer_weights=np.round(lw, 4).tolist(),
                               commit=p2.commit(), **p2.metrics(y[idx], p.argmax(1), ds[idx]))
                    record("early_cross", rec, idx=idx, proba=p.astype(np.float32))
                    print(f"{rid:48s} F1={rec['macro_f1']:.3f}", flush=True)
        del E


# ---------- summary ----------

def _load(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


def part_summary():
    ms = p2._ms
    cols = ("macro_f1", "uar", "weighted_f1", "accuracy", "macro_f1_ravdess", "macro_f1_cremad")
    L = ["# Phase 4 summary (generated by `research/phase4_run.py --part summary`)\n",
         "WavLM + graph fusion. Mean ± SD over calibration seeds (calibration-draw variability "
         "only). All rows of a block are scored on identical clips; Δ is paired against frozen "
         "WavLM alone (same checkpoint, same calibration draw).\n"]
    w3 = {r["id"]: r for r in _load(os.path.join(p3.OUT, "cv.jsonl"))}
    w3c = {r["id"]: r for r in _load(os.path.join(p3.OUT, "cross.jsonl"))}
    fused = _load(os.path.join(OUT, "late.jsonl")) + _load(os.path.join(OUT, "early.jsonl"))
    hdr = ("| model | k | n_eval | Macro-F1 | UAR | Weighted-F1 | Accuracy | F1 RAVDESS | F1 CREMA-D "
           "| Δ macro-F1 vs WavLM | seeds |")

    def row(name, k, rs, deltas):
        return (f"| {name} | {k} | {rs[0]['n_eval']} | "
                + " | ".join(ms([r.get(c, np.nan) for r in rs]) for c in cols)
                + f" | {ms(deltas) if deltas else '—'} | {len(rs)} |")

    for protocol, rule in (("A", "all"), ("B", "all"), ("B", "cremad")):
        sub = f"{protocol}{'-cremad' if rule == 'cremad' else ''}"
        recs = [r for r in fused if r["protocol"] == protocol and r["eval_rule"] == rule]
        if not recs:
            continue
        L += [f"\n## Protocol {sub}\n", hdr, "|---" * 11 + "|"]
        rows = defaultdict(list)
        for r in recs:
            rows[(r["checkpoint"], r["model"], r["k"])].append(r)
        for tag in sorted({r["checkpoint"] for r in recs}):
            for k in sorted({r["k"] for r in recs}):
                base = [w3[f"wavlm-{tag}_{sub}_k{k}_s{s}"] for s in CFG["calibration_seeds"]
                        if f"wavlm-{tag}_{sub}_k{k}_s{s}" in w3]
                if base:
                    L.append(row(f"WavLM ({tag}) [Phase 3]", k, base, None))
                for key in sorted(x for x in rows if x[0] == tag and x[2] == k):
                    rs = rows[key]
                    dl = [r["macro_f1"] - w3[f"wavlm-{tag}_{sub}_k{k}_s{r['calib_seed']}"]["macro_f1"]
                          for r in rs if f"wavlm-{tag}_{sub}_k{k}_s{r['calib_seed']}" in w3]
                    L.append(row(key[1], k, rs, dl))
    cr = _load(os.path.join(OUT, "late_cross.jsonl")) + _load(os.path.join(OUT, "early_cross.jsonl"))
    if cr:
        L += ["\n## Cross-corpus (Protocol A calibration on the target corpus)\n",
              "| train → test | model | k | n_eval | Macro-F1 | UAR | Δ macro-F1 vs WavLM | seeds |",
              "|---|---|---|---|---|---|---|---|"]
        rows = defaultdict(list)
        for r in cr:
            rows[(r["train"], r["test"], r["checkpoint"], r["model"], r["k"])].append(r)
        for key in sorted(rows):
            rs = rows[key]
            ref = lambda r: w3c.get(f"cross_{r['train']}-{r['test']}_wavlm-{r['checkpoint']}_A_k{r['k']}_s{r['calib_seed']}")  # noqa: E731
            dl = [r["macro_f1"] - ref(r)["macro_f1"] for r in rs if ref(r)]
            L.append(f"| {key[0]} → {key[1]} | {key[3]} | {key[4]} | {rs[0]['n_eval']} | "
                     f"{ms([r['macro_f1'] for r in rs])} | {ms([r['uar'] for r in rs])} | "
                     f"{ms(dl) if dl else '—'} | {len(rs)} |")
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True,
                    choices=["late", "late_cross", "early", "early_cross", "summary"])
    ap.add_argument("--models", nargs="+", default=CFG["early_fusion"]["checkpoints"])
    a = ap.parse_args()
    {"late": part_late, "late_cross": part_late_cross, "early": lambda: part_early(a.models),
     "early_cross": lambda: part_early_cross(a.models), "summary": part_summary}[a.part]()
