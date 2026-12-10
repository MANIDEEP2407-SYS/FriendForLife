"""
Train and evaluate the Stage 4 voice-mood model on RAVDESS.

Research question: do feature-relationship GRAPH features help beyond plain voice
statistics, and does comparing to a speaker's own BASELINE help?

Fair testing: speaker-independent cross-validation (each fold tests on actors never
seen in training), so scores reflect new voices, not memorised ones.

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

DATA = os.path.join(HERE, "data", "ravdess")
CACHE = os.path.join(HERE, "data", "ravdess_features.npz")
RESULTS = os.path.join(HERE, "results.md")


def _one(path):
    import librosa
    y, _ = librosa.load(path, sr=mg.SR)
    f = mg.features(y, mg.SR)
    parts = os.path.basename(path)[:-4].split("-")  # modality-channel-emotion-intensity-stmt-rep-actor
    return f, int(parts[2]), int(parts[6])


def load_features():
    if os.path.exists(CACHE):
        d = np.load(CACHE)
        return {k: d[k] for k in d.files}
    files = sorted(glob.glob(os.path.join(DATA, "**", "*.wav"), recursive=True))
    print(f"Extracting features from {len(files)} recordings...")
    t = time.time()
    out = Parallel(n_jobs=-1, verbose=0)(delayed(_one)(p) for p in files)
    out = [o for o in out if o[0] is not None]
    d = {k: np.array([o[0][k] for o in out]) for k in ("plain", "graph", "both")}
    d["emotion"] = np.array([o[1] for o in out])
    d["actor"] = np.array([o[2] for o in out])
    np.savez_compressed(CACHE, **d)
    print(f"Done in {time.time() - t:.0f}s ({len(out)} usable).")
    return d


def personalise(X, groups):
    """z-score each speaker's features against their own average (their 'normal' voice)."""
    Xn = np.empty_like(X)
    for g in np.unique(groups):
        m = groups == g
        Xn[m] = (X[m] - X[m].mean(0)) / (X[m].std(0) + 1e-6)
    return Xn


def make_models():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    return {
        "SVM": lambda: make_pipeline(StandardScaler(), SVC(C=10, gamma="scale",
                                                           probability=True, class_weight="balanced")),
        "GradBoost": lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                                            class_weight="balanced", random_state=0),
    }


def evaluate(X, y, groups, make):
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import GroupKFold
    pred = np.empty_like(y)
    for tr, te in GroupKFold(n_splits=6).split(X, y, groups):
        m = make().fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    return f1_score(y, pred, average="macro"), accuracy_score(y, pred), pred


def main():
    from sklearn.metrics import confusion_matrix

    d = load_features()
    groups = d["actor"]
    tasks = {"4 moods": np.array([mg.RAVDESS_TO_MOOD[e] for e in d["emotion"]]),
             "8 emotions": d["emotion"]}
    models = make_models()
    rows, best = [], None

    for task, y in tasks.items():
        for kind in ("plain", "graph", "both"):
            for norm in ("general", "personal"):
                X = d[kind] if norm == "general" else personalise(d[kind], groups)
                for mname, make in models.items():
                    f1, acc, pred = evaluate(X, y, groups, make)
                    rows.append((task, kind, norm, mname, f1, acc))
                    print(f"{task:10s} {kind:6s} {norm:9s} {mname:9s}  macro-F1={f1:.3f}  acc={acc:.3f}")
                    if task == "4 moods" and (best is None or f1 > best[0]):
                        best = (f1, kind, norm, mname, pred, y)

    # train final models on all data with the best feature set + classifier
    f1, kind, norm, mname, pred, y4 = best
    make = models[mname]
    bundle = {"kind": kind, "classifier": mname,
              "general": make().fit(d[kind], y4),
              "personal": make().fit(personalise(d[kind], groups), y4)}
    import joblib
    joblib.dump(bundle, mg.MODEL_PATH)

    chance4 = 1 / 4
    cm = confusion_matrix(y4, pred)
    with open(RESULTS, "w", encoding="utf-8") as f:
        f.write("# Stage 4 results: voice mood from feature graphs (RAVDESS)\n\n")
        f.write(f"{len(y4)} recordings, 24 actors, speaker-independent 6-fold CV "
                "(test actors never seen in training).\n\n")
        f.write("Feature sets: **plain** = averages/spread of 15 voice features + pause/rate; "
                "**graph** = feature-relationship graph (edge weights, centrality, clustering) "
                "+ temporal graph dynamics; **both** = combined.\n"
                "**personal** = each speaker compared with their own average voice.\n\n")
        f.write("| Task | Features | Baseline | Classifier | Macro-F1 | Accuracy |\n|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]:.3f} | {r[5]:.3f} |\n")
        f.write(f"\nChance level: 4 moods ≈ {chance4:.2f} accuracy, 8 emotions ≈ 0.125.\n\n")
        f.write(f"**Saved model:** {kind} features, {mname}, best on 4 moods with {norm} "
                f"baseline (macro-F1 {f1:.3f}).\n\n")
        f.write("Confusion matrix for that model (rows = true, cols = predicted):\n\n| |"
                + "|".join(mg.MOODS) + "|\n|" + "---|" * (len(mg.MOODS) + 1) + "\n")
        for i, name in enumerate(mg.MOODS):
            f.write(f"| {name} |" + "|".join(str(v) for v in cm[i]) + "|\n")
        f.write("\nCaveats: RAVDESS is acted, exaggerated emotion recorded in a studio by 24 "
                "North American actors; real everyday speech will score lower. 'Personal' "
                "normalisation here uses each actor's whole set of clips, the stand-in for a "
                "user's running baseline. RAVDESS is licensed CC BY-NC-SA 4.0 (non-commercial).\n")
    print(f"\nSaved {mg.MODEL_PATH}\nResults written to {RESULTS}")


if __name__ == "__main__":
    main()
