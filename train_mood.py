"""
Train and evaluate the voice-mood model on RAVDESS + CREMA-D.

Research questions:
  1. Do feature-relationship GRAPH features help beyond plain voice statistics?
  2. Does comparing to a speaker's own BASELINE ("personal") help?
  3. Does it work on a DIFFERENT dataset than it was trained on (cross-corpus)?

Fair testing: speaker-independent cross-validation (test speakers are never in
training), plus train-on-one-dataset / test-on-the-other.

Run:  python train_mood.py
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
RESULTS = os.path.join(HERE, "results.md")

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


def personalise(X, groups):
    """z-score each speaker's features against their own average (their 'normal' voice)."""
    Xn = np.empty_like(X)
    for g in np.unique(groups):
        m = groups == g
        Xn[m] = (X[m] - X[m].mean(0)) / (X[m].std(0) + 1e-6)
    return Xn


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


def main():
    from sklearn.metrics import confusion_matrix

    t0 = time.time()
    d = load_features()
    y, groups, ds = d["mood"], d["actor"], d["dataset"]
    models = make_models()
    rows, cross, best = [], [], None

    print(f"{len(y)} clips | RAVDESS {np.sum(ds == 0)}, CREMA-D {np.sum(ds == 1)} | "
          f"{len(np.unique(groups))} speakers")

    # 1+2: combined data, speaker-independent CV
    for kind in ("plain", "graph", "both"):
        for norm in ("general", "personal"):
            X = d[kind] if norm == "general" else personalise(d[kind], groups)
            for mname, make in models.items():
                pred = evaluate(X, y, groups, make)
                f1, acc = scores(y, pred)
                per = [scores(y[ds == k], pred[ds == k])[0] for k in (0, 1)]
                rows.append((kind, norm, mname, f1, acc, per[0], per[1]))
                print(f"{kind:6s} {norm:9s} {mname:9s} F1={f1:.3f} acc={acc:.3f} "
                      f"(RAVDESS {per[0]:.3f}, CREMA-D {per[1]:.3f})  [{time.time() - t0:.0f}s]")
                if best is None or f1 > best[0]:
                    best = (f1, kind, norm, mname, pred)

    # 3: cross-corpus with the best feature set / baseline / classifier
    f1b, kind, norm, mname, pred = best
    X = d[kind] if norm == "general" else personalise(d[kind], groups)
    for a, b in ((0, 1), (1, 0)):
        m = models[mname]().fit(X[ds == a], y[ds == a])
        f1, acc = scores(y[ds == b], m.predict(X[ds == b]))
        cross.append((DATASETS[a], DATASETS[b], f1, acc))
        print(f"train {DATASETS[a]} -> test {DATASETS[b]}: F1={f1:.3f} acc={acc:.3f}")

    # final models on everything (probabilities needed live)
    make = make_models(probability=True)[mname]
    bundle = {"kind": kind, "classifier": mname,
              "general": make().fit(d[kind], y),
              "personal": make().fit(personalise(d[kind], groups), y)}
    import joblib
    joblib.dump(bundle, mg.MODEL_PATH)

    cm = confusion_matrix(y, pred)
    with open(RESULTS, "w", encoding="utf-8") as f:
        f.write("# Voice mood results: RAVDESS + CREMA-D\n\n")
        f.write(f"{len(y)} clips from {len(np.unique(groups))} speakers "
                f"(RAVDESS {np.sum(ds == 0)}, CREMA-D {np.sum(ds == 1)}). Task: 4 moods "
                f"({', '.join(mg.MOODS)}). Chance ≈ 0.25.\n\n")
        f.write("Feature sets: **plain** = averages/spread of 15 voice features + pause/rate; "
                "**graph** = feature-relationship graph (edge weights, centrality, clustering) + "
                "temporal graph dynamics; **both** = combined. **personal** = each speaker "
                "compared with their own average voice.\n\n")
        f.write("## Speaker-independent 6-fold CV (test speakers never seen in training)\n\n"
                "| Features | Baseline | Classifier | Macro-F1 | Accuracy | F1 on RAVDESS | F1 on CREMA-D |\n"
                "|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]:.3f} | {r[4]:.3f} | {r[5]:.3f} | {r[6]:.3f} |\n")
        f.write(f"\n## Cross-dataset ({kind}, {norm}, {mname})\n\n"
                "Trained on one dataset only, tested on the other: closest to how it will "
                "behave on a new person's real voice.\n\n| Train | Test | Macro-F1 | Accuracy |\n|---|---|---|---|\n")
        for c in cross:
            f.write(f"| {c[0]} | {c[1]} | {c[2]:.3f} | {c[3]:.3f} |\n")
        f.write(f"\n**Saved model:** {kind} features, {mname}, {norm} baseline "
                f"(macro-F1 {f1b:.3f}).\n\nConfusion matrix (rows = true, cols = predicted):\n\n| |"
                + "|".join(mg.MOODS) + "|\n|" + "---|" * (len(mg.MOODS) + 1) + "\n")
        for i, name in enumerate(mg.MOODS):
            f.write(f"| {name} |" + "|".join(str(v) for v in cm[i]) + "|\n")
        f.write("\nCaveats: both datasets are acted emotion; real everyday speech will score lower. "
                "'Personal' uses each speaker's whole set of clips as the stand-in for a user's "
                "running baseline.\n\nLicences: RAVDESS CC BY-NC-SA 4.0 (non-commercial); "
                "CREMA-D Open Database License (ODbL). The saved model is trained on both, so the "
                "non-commercial RAVDESS terms apply to it.\n")
    print(f"\nSaved {mg.MODEL_PATH}\nResults: {RESULTS}\nTotal {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
