"""
Train and evaluate the voice-mood model on RAVDESS + CREMA-D.

Research questions:
  1. Do feature-relationship GRAPH features help beyond plain voice statistics?
  2. Does comparing to a speaker's own BASELINE ("personal") help?
  3. Does it work on a DIFFERENT dataset than it was trained on (cross-corpus)?

Fair testing: speaker-independent cross-validation (test speakers are never in
training), plus train-on-one-dataset / test-on-the-other.

Run:  python train_mood.py            (leak-free evaluation; add --export to rewrite the bot model)
"""

import glob
import os
import sys
import time

import numpy as np
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mood_graph as mg  # noqa: E402

DATA = os.path.join(HERE, "data")
CACHE = os.path.join(DATA, "features_all.npz")
RESULTS = os.path.join(HERE, "research", "results", "train_mood_leakfree.json")  # results.md = historical

# CREMA-D emotion codes -> the bot's 4 moods (calm, happy/excited, sad/down, stressed/upset)
CREMA_TO_MOOD = {"NEU": 0, "HAP": 1, "SAD": 2, "ANG": 3, "DIS": 3, "FEA": 3}
DATASETS = ["RAVDESS", "CREMA-D"]


def list_recordings():
    """[(path, mood, speaker_id, dataset_index)] in a fixed order shared by all models."""
    recs = []
    for p in sorted(glob.glob(os.path.join(DATA, "ravdess", "**", "*.wav"), recursive=True)):
        parts = os.path.basename(p)[:-4].split("-")   # modality-channel-emotion-intensity-stmt-rep-actor
        recs.append((p, mg.RAVDESS_TO_MOOD[int(parts[2])], int(parts[6]), 0))
    for p in sorted(glob.glob(os.path.join(DATA, "cremad", "AudioWAV", "*.wav"))):
        parts = os.path.basename(p)[:-4].split("_")   # actor_sentence_emotion_level
        if parts[2] in CREMA_TO_MOOD:
            recs.append((p, CREMA_TO_MOOD[parts[2]], int(parts[0]), 1))  # speaker ids 1001+ (no clash)
    return recs


def _one(path):
    import librosa
    try:
        y, _ = librosa.load(path, sr=mg.SR)
        return mg.features(y, mg.SR)
    except Exception:
        return None  # a few CREMA-D files are empty/corrupt


def load_features():
    recs = list_recordings()
    if os.path.exists(CACHE):
        d = np.load(CACHE)
        d = {k: d[k] for k in d.files}
        if len(d["paths"]) == len(recs):
            return d
    print(f"Extracting features from {len(recs)} recordings...")
    t = time.time()
    out = Parallel(n_jobs=-1, verbose=0)(delayed(_one)(r[0]) for r in recs)
    keep = [i for i, o in enumerate(out) if o is not None]
    d = {k: np.array([out[i][k] for i in keep]) for k in ("plain", "graph", "both")}
    d["mood"] = np.array([recs[i][1] for i in keep])
    d["actor"] = np.array([recs[i][2] for i in keep])
    d["dataset"] = np.array([recs[i][3] for i in keep])
    d["paths"] = np.array([os.path.relpath(recs[i][0], DATA) for i in keep])
    np.savez_compressed(CACHE, **d)
    print(f"Done in {time.time() - t:.0f}s ({len(keep)} usable, {len(recs) - len(keep)} skipped).")
    return d


def personalise_transductive(X, groups):
    """LEGACY, LEAKY - kept only to reproduce the historical results (research/PHASE0_AUDIT.md, L1).

    z-scores each speaker against statistics of ALL their clips, including the clips that are
    then evaluated. Do not use for any reported result; use `calibrate_split` instead."""
    Xn = np.empty_like(X)
    for g in np.unique(groups):
        m = groups == g
        Xn[m] = (X[m] - X[m].mean(0)) / (X[m].std(0) + 1e-6)
    return Xn


# ---------- leakage-free k-shot calibration (Phase 1) ----------

K_DEFAULT, POOL_SIZE, SHRINK = 20, 20, 5.0   # fixed a priori; see research/METHODOLOGY.md


def neutral_mask(d):
    import calibration as cal
    return cal.neutral_mask_from_paths(d["paths"])


def calibrate_split(X, groups, tr, plan, k, seed=0, neutral=None, shrink=SHRINK, mean_shrink=0.0):
    """Personal normalisation for one train/test split without test leakage.

    * k = 0: X returned unchanged (the original non-personalised setting).
    * training speakers: matched k-shot draw from their own clips (training data only).
    * test speakers: the first k clips of their calibration pool in `plan`, nothing else.
    * variance shrinkage prior: within-speaker variance of TRAINING speakers only.
    Test speakers whose pool is smaller than k are left un-normalised (NaN rows) so they
    cannot be scored by accident; callers restrict evaluation to feasible speakers.
    Returns (Xn, stats) with stats = {speaker: (mu, sd)}.
    """
    import calibration as cal
    if k == 0:
        return X, {}
    groups = np.asarray(groups)
    tr_spk = np.unique(groups[tr])
    te_spk = np.setdiff1d(np.unique(groups), tr_spk)
    prior = cal.prior_variance([X[groups == s] for s in tr_spk]) if shrink else None
    cal_sets = cal.train_calibration(groups, tr, k, plan.protocol, seed, neutral)
    missing = [s for s, c in cal_sets.items() if len(c) == 0]
    if missing:
        raise ValueError(f"training speakers without calibration clips: {missing}")
    cal_sets.update({s: plan.calibration(s, k) for s in te_spk})
    Xn = np.full(X.shape, np.nan)

    def apply(i, mu, sd):
        Xn[i] = cal.apply_stats(X[i], mu, sd)

    # mean_shrink (Phase 5 ablation, default off): shrink the speaker mean toward the mean of the
    # training speakers' means (training split only)
    pmean = np.mean([X[groups == s].mean(0) for s in tr_spk], 0) if mean_shrink else None
    stats = cal.normalise(lambda idx: X[idx], apply, cal_sets, groups, prior, shrink, pmean, mean_shrink)
    return Xn, stats


def evaluate_calibrated(X, y, groups, make, k, plan, splits=None, eval_speakers=None,
                        seed=0, neutral=None, shrink=SHRINK, mean_shrink=0.0):
    """Out-of-split predictions on the common evaluation set (clips outside calibration pools).

    eval_speakers defaults to the speakers whose pool holds >= k clips. Returns (eval_idx, pred).
    Calibration clips are never scored; evaluation labels are only used for training folds."""
    groups = np.asarray(groups)
    if eval_speakers is None:
        eval_speakers = plan.feasible_speakers(k)
    eval_idx = plan.eval_indices(np.where(np.isin(groups, eval_speakers))[0])
    pred = np.full(len(y), -1)
    for tr, te in (splits if splits is not None else folds(groups)):
        te_eval = np.intersect1d(te, eval_idx)
        if len(te_eval) == 0:
            continue
        Xn, _ = calibrate_split(X, groups, tr, plan, k, seed, neutral, shrink, mean_shrink)
        pred[te_eval] = make().fit(Xn[tr], y[tr]).predict(Xn[te_eval])
    scored = eval_idx[pred[eval_idx] >= 0]
    return scored, pred[scored]


def make_models(probability=False):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    return {
        "SVM": lambda: make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", probability=probability,
                                                           class_weight="balanced")),
        "GradBoost": lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                                            class_weight="balanced", random_state=0),
    }


def folds(groups):
    from sklearn.model_selection import GroupKFold
    return list(GroupKFold(n_splits=6).split(groups, groups, groups))


def evaluate(X, y, groups, make):
    pred = np.empty_like(y)
    for tr, te in folds(groups):
        pred[te] = make().fit(X[tr], y[tr]).predict(X[te])
    return pred


def scores(y, pred):
    from sklearn.metrics import accuracy_score, f1_score
    return f1_score(y, pred, average="macro"), accuracy_score(y, pred)


def full_metrics(y, pred, n_classes=4):
    from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                                 precision_score, recall_score)
    labels = list(range(n_classes))
    return {"macro_f1": float(f1_score(y, pred, average="macro")),
            "weighted_f1": float(f1_score(y, pred, average="weighted")),
            "accuracy": float(accuracy_score(y, pred)),
            "uar": float(recall_score(y, pred, average="macro")),
            "per_class_precision": precision_score(y, pred, labels=labels, average=None,
                                                   zero_division=0).round(4).tolist(),
            "per_class_recall": recall_score(y, pred, labels=labels, average=None,
                                             zero_division=0).round(4).tolist(),
            "confusion": confusion_matrix(y, pred, labels=labels).tolist()}


def main(export=False, k=K_DEFAULT, seed=0):
    """Leakage-free evaluation (Phase 1 protocol). 'personal' = k-shot Protocol A calibration.

    Every row is scored on the same clips: all clips outside each speaker's calibration pool.
    No configuration is selected on test folds. The deployed model is only rewritten with
    --export (fixed configuration: both features, GradBoost)."""
    import json
    import calibration as cal

    t0 = time.time()
    d = load_features()
    y, groups, ds = d["mood"], d["actor"], d["dataset"]
    models = make_models()
    plan = cal.make_plan(groups, pool_size=POOL_SIZE, protocol="A", seed=seed)
    rows, cross = [], []
    print(f"{len(y)} clips | RAVDESS {np.sum(ds == 0)}, CREMA-D {np.sum(ds == 1)} | "
          f"{len(np.unique(groups))} speakers | calibration pool {POOL_SIZE}/speaker, k={k}")

    for kind in ("plain", "graph", "both"):
        for kk, norm in ((0, "general"), (k, f"personal k={k}")):
            for mname, make in models.items():
                idx, pred = evaluate_calibrated(d[kind], y, groups, make, kk, plan, seed=seed)
                m = full_metrics(y[idx], pred)
                m.update(features=kind, baseline=norm, classifier=mname, n_eval=len(idx),
                         f1_ravdess=scores(y[idx][ds[idx] == 0], pred[ds[idx] == 0])[0],
                         f1_cremad=scores(y[idx][ds[idx] == 1], pred[ds[idx] == 1])[0])
                rows.append(m)
                print(f"{kind:6s} {norm:13s} {mname:9s} F1={m['macro_f1']:.3f} "
                      f"UAR={m['uar']:.3f} acc={m['accuracy']:.3f}  [{time.time() - t0:.0f}s]")

    for kk, norm in ((0, "general"), (k, f"personal k={k}")):
        for mname, make in models.items():
            for a, b in ((0, 1), (1, 0)):
                split = [(np.where(ds == a)[0], np.where(ds == b)[0])]
                idx, pred = evaluate_calibrated(d["both"], y, groups, make, kk, plan,
                                                splits=split, seed=seed)
                m = full_metrics(y[idx], pred)
                m.update(train=DATASETS[a], test=DATASETS[b], baseline=norm, classifier=mname)
                cross.append(m)
                print(f"{DATASETS[a]} -> {DATASETS[b]} {norm} {mname}: F1={m['macro_f1']:.3f}")

    os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
    with open(RESULTS, "w", encoding="utf-8") as f:
        json.dump({"cv": rows, "cross": cross, "calibration": plan.metadata(k),
                   "seconds": time.time() - t0}, f, indent=1)

    if export:  # fixed a priori, not chosen on the folds above
        kind, mname = "both", "GradBoost"
        make = make_models(probability=True)[mname]
        Xp, _ = calibrate_split(d[kind], groups, np.arange(len(y)), plan, 15, seed)  # live baseline: 15 clips
        import joblib
        joblib.dump({"kind": kind, "classifier": mname, "general": make().fit(d[kind], y),
                     "personal": make().fit(Xp, y)}, mg.MODEL_PATH)
        print(f"Saved {mg.MODEL_PATH}")
    print(f"Results: {RESULTS}\nTotal {time.time() - t0:.0f}s")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true", help="also rewrite models/mood_model.joblib")
    ap.add_argument("--k", type=int, default=K_DEFAULT)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    main(export=a.export, k=a.k, seed=a.seed)
