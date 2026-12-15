"""
Phase 7: the five corpora as one aligned table, for cross-language / cross-corpus evaluation.

Order: RAVDESS + CREMA-D (train_mood order), then CaFE, SUBESCO, Emozionalmente (multilingual.py).

  python crosslingual.py --egemaps      eGeMAPSv02 functionals for every clip (cached)
  python crosslingual.py --windows      TGAT window graphs for the Phase 6 corpora (cached)
"""

import argparse
import os

import numpy as np

import multilingual as ml
import train_mood as tm

CORPORA = ("ravdess", "cremad") + ml.CORPORA
EGEMAPS = os.path.join(ml.DATA, "egemaps_all.npz")


def windows_path(name):
    return os.path.join(ml.ML, f"windows_{name}.npz")


def load_base():
    """plain, graph, both, mood, actor, paths, corpus (index into CORPORA) for all clips."""
    d = tm.load_features()
    parts = [dict(d, corpus=d["dataset"])]
    for i, c in enumerate(ml.CORPORA):
        m = ml.load(c)
        parts.append(dict(m, corpus=np.full(len(m["mood"]), 2 + i)))
    return {k: np.concatenate([p[k] for p in parts])
            for k in ("plain", "graph", "both", "mood", "actor", "paths", "corpus")}


def load_all():
    d = load_base()
    e = np.load(EGEMAPS)
    assert (e["paths"] == d["paths"]).all(), "eGeMAPS cache out of sync"
    d["egemaps"] = e["egemaps"]
    return d


def load_wavlm(tag, paths):
    import wavlm_ser as w
    files = [w.cache_path(tag)] + [ml.wavlm_path(c, tag) for c in ml.CORPORA]
    E, off = None, 0
    for f in files:                                  # fill one array: avoids a second full copy
        z = np.load(f)
        e, p = z["emb"], z["paths"]
        assert (p == paths[off:off + len(p)]).all(), f"{f} out of sync"
        if E is None:
            E = np.empty((len(paths),) + e.shape[1:], np.float16)
        E[off:off + len(p)] = e
        off += len(p)
    assert off == len(paths)
    return E


def load_windows(d):
    import tgat
    w = [tgat.load_data()] + [np.load(windows_path(c)) for c in ml.CORPORA]
    X, C, T = (np.concatenate([p[k] for p in w]) for k in ("X", "C", "T"))
    assert len(T) == len(d["mood"])
    assert (np.concatenate([p["actor"] for p in w]) == d["actor"]).all()
    return X, C, T


def split(corpus, target):
    """(train indices, test indices) of a configs/phase7.json target."""
    of = lambda names: np.where(np.isin(corpus, [CORPORA.index(c) for c in names]))[0]  # noqa: E731
    assert not set(target["train"]) & set(target["test"])
    return of(target["train"]), of(target["test"])


# ---------- extraction ----------

def _egemaps(paths):
    import librosa
    import opensmile
    s = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                        feature_level=opensmile.FeatureLevel.Functionals)
    out = []
    for p in paths:
        y, _ = librosa.load(os.path.join(ml.DATA, p), sr=16000)
        out.append(s.process_signal(y, 16000).to_numpy()[0])
    return np.array(out), list(s.feature_names)


def extract_egemaps(n_jobs=16):
    from joblib import Parallel, delayed
    paths = load_base()["paths"]
    res = Parallel(n_jobs=n_jobs)(delayed(_egemaps)(c) for c in np.array_split(paths, len(paths) // 100))
    X = np.concatenate([r[0] for r in res]).astype(np.float64)
    print(f"eGeMAPS {X.shape}, non-finite values: {np.sum(~np.isfinite(X))}")
    np.savez(EGEMAPS, egemaps=np.nan_to_num(X, posinf=0.0, neginf=0.0), paths=paths, names=np.array(res[0][1]))


def extract_windows(name, n_jobs=16):
    from joblib import Parallel, delayed
    import tgat
    d = ml.load(name)
    out = Parallel(n_jobs=n_jobs, batch_size=16)(
        delayed(tgat._one)(os.path.join(ml.DATA, p)) for p in d["paths"])
    assert all(o is not None for o in out)
    np.savez_compressed(windows_path(name), X=np.stack([o[0] for o in out]), C=np.stack([o[1] for o in out]),
                        T=np.array([o[2] for o in out]), actor=d["actor"], paths=d["paths"])
    print(f"windows {name}: {len(out)}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--egemaps", action="store_true")
    ap.add_argument("--windows", action="store_true")
    a = ap.parse_args()
    if a.egemaps:
        extract_egemaps()
    if a.windows:
        for c in ml.CORPORA:
            extract_windows(c)
