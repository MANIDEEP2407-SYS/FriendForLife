"""
Phase 0: reproduce the historical (pre-fix) results WITHOUT modifying the original code.

This script imports the original train_mood.py / tgat.py functions and re-runs
their evaluation exactly as written, including the known `personalise()` leakage,
so that the historical baseline can be confirmed before anything is changed.

Differences from running `python train_mood.py` / `python tgat.py` directly:
  * nothing is written to models/ or to results.md / results_tgat.md
  * additional metrics (weighted-F1, UAR, per-class P/R, confusion) are recorded
  * an optional check re-extracts features from audio and compares with the cache

Output: research/results/phase0_<part>.json

Since Phase 1 the leaky functions are named personalise_transductive / cv_tgat_legacy.

Run:
  python research/phase0_reproduce.py --part svm      # train_mood.py CV table (~17 min)
  python research/phase0_reproduce.py --part tgat     # tgat.py CV table (GPU)
  python research/phase0_reproduce.py --part cache    # cache vs fresh extraction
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

import train_mood as tm  # noqa: E402

OUT_DIR = os.path.join(HERE, "results")
# one file per part so parts can run in parallel


def full_metrics(y, pred, n_classes=4):
    from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                                 precision_score, recall_score)
    labels = list(range(n_classes))
    return {
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "weighted_f1": float(f1_score(y, pred, average="weighted")),
        "accuracy": float(accuracy_score(y, pred)),
        "uar": float(recall_score(y, pred, average="macro")),
        "per_class_precision": precision_score(y, pred, labels=labels, average=None,
                                               zero_division=0).round(4).tolist(),
        "per_class_recall": recall_score(y, pred, labels=labels, average=None,
                                         zero_division=0).round(4).tolist(),
        "confusion": confusion_matrix(y, pred, labels=labels).tolist(),
    }


def save(key, value):
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, f"phase0_{key}.json"), "w") as f:
        json.dump(value, f, indent=1)


def part_svm():
    t0 = time.time()
    d = tm.load_features()
    y, groups, ds = d["mood"], d["actor"], d["dataset"]
    rows, best = [], None
    for kind in ("plain", "graph", "both"):
        for norm in ("general", "personal"):
            X = d[kind] if norm == "general" else tm.personalise_transductive(d[kind], groups)
            for mname, make in tm.make_models().items():
                pred = tm.evaluate(X, y, groups, make)
                m = full_metrics(y, pred)
                m.update(features=kind, baseline=norm, classifier=mname,
                         f1_ravdess=float(tm.scores(y[ds == 0], pred[ds == 0])[0]),
                         f1_cremad=float(tm.scores(y[ds == 1], pred[ds == 1])[0]))
                rows.append(m)
                print(f"{kind:6s} {norm:9s} {mname:9s} F1={m['macro_f1']:.3f} "
                      f"acc={m['accuracy']:.3f} [{time.time() - t0:.0f}s]", flush=True)
                if best is None or m["macro_f1"] > best[0]:
                    best = (m["macro_f1"], kind, norm, mname)
    _, kind, norm, mname = best
    X = d[kind] if norm == "general" else tm.personalise_transductive(d[kind], groups)
    cross = []
    for a, b in ((0, 1), (1, 0)):
        model = tm.make_models()[mname]().fit(X[ds == a], y[ds == a])
        m = full_metrics(y[ds == b], model.predict(X[ds == b]))
        m.update(train=tm.DATASETS[a], test=tm.DATASETS[b], config=[kind, norm, mname])
        cross.append(m)
        print(f"{tm.DATASETS[a]} -> {tm.DATASETS[b]} F1={m['macro_f1']:.3f}", flush=True)
    save("train_mood", {"cv": rows, "cross": cross, "seconds": time.time() - t0})


def part_tgat():
    import tgat
    t0 = time.time()
    d = tgat.load_data()
    X, C, T, y, groups, ds = d["X"], d["C"], d["T"], d["mood"], d["actor"], d["dataset"]
    feats = tm.load_features()
    assert (feats["actor"] == groups).all() and (feats["mood"] == y).all()
    rows = []
    for personal in (False, True):
        base = "personal" if personal else "general"
        Xs = tm.personalise_transductive(feats["both"], groups) if personal else feats["both"]
        g, ep = tgat.cv_tgat_legacy(X, C, T, y, groups, personal)
        s = np.zeros_like(g)
        for tr, te in tm.folds(groups):
            s[te] = tgat.svm_scores(Xs, y, tr, te)
        for name, p in (("SVM", s), ("TGAT", g), ("TGAT+SVM", (g + s) / 2)):
            m = full_metrics(y, p.argmax(1))
            m.update(baseline=base, model=name, median_best_epoch=ep,
                     f1_ravdess=float(tm.scores(y[ds == 0], p[ds == 0].argmax(1))[0]),
                     f1_cremad=float(tm.scores(y[ds == 1], p[ds == 1].argmax(1))[0]))
            rows.append(m)
            print(f"{base:9s} {name:9s} F1={m['macro_f1']:.3f} acc={m['accuracy']:.3f} "
                  f"[{time.time() - t0:.0f}s]", flush=True)
    save("tgat", {"cv": rows, "seeds": list(tgat.SEEDS), "seconds": time.time() - t0})


def part_cache():
    """Is the feature cache what the current code produces? (cache is keyed only on clip count)"""
    import librosa
    import mood_graph as mg
    d = tm.load_features()
    rng = np.random.default_rng(0)
    idx = rng.choice(len(d["paths"]), size=200, replace=False)
    diffs = []
    for i in idx:
        y, _ = librosa.load(os.path.join(tm.DATA, str(d["paths"][i])), sr=mg.SR)
        f = mg.features(y, mg.SR)["both"]
        diffs.append(float(np.max(np.abs(f - d["both"][i]) / (np.abs(d["both"][i]) + 1e-6))))
    res = {"n_checked": len(idx), "max_rel_diff": max(diffs),
           "n_exact_within_1e-4": int(np.sum(np.array(diffs) < 1e-4))}
    print(res)
    save("cache_check", res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["svm", "tgat", "cache"], required=True)
    {"svm": part_svm, "tgat": part_tgat, "cache": part_cache}[ap.parse_args().part]()
