"""
Phase 6: multilingual corpora (openly licensed, downloaded from their official Zenodo records
into the git-ignored data/multilingual/; see research/PHASE6_DATA.md).

  cafe            Canadian French, 12 actors           CC BY-NC-SA 4.0  (Zenodo 1478765, 48 kHz version)
  subesco         Bangla, 20 actors                    CC BY 4.0        (Zenodo 4526477)
  emozionalmente  Italian, 431 crowd-sourced actors    CC BY 4.0        (Zenodo 12616095)

Emotion -> mood mapping is the RAVDESS mapping already used by the project:
neutral -> calm, joy/happiness + surprise -> happy/excited, sadness -> sad/down,
anger + fear + disgust -> stressed/upset.

  python multilingual.py --features <name>       classical plain/graph/both features (cached)
  python multilingual.py --wavlm <name> <tag>    frozen WavLM embeddings (cached)
"""

import argparse
import csv
import glob
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
ML = os.path.join(DATA, "multilingual")
CORPORA = ("cafe", "subesco", "emozionalmente")
MOOD = {"neutral": 0, "joy": 1, "surprise": 1, "sadness": 2, "anger": 3, "fear": 3, "disgust": 3}
LANG = {"cafe": "fr-CA", "subesco": "bn", "emozionalmente": "it"}
CAFE_CODE = {"C": "anger", "D": "disgust", "J": "joy", "N": "neutral", "P": "fear", "S": "surprise",
             "T": "sadness"}
SUBESCO_CODE = {"ANGRY": "anger", "DISGUST": "disgust", "FEAR": "fear", "HAPPY": "joy",
                "NEUTRAL": "neutral", "SAD": "sadness", "SURPRISE": "surprise"}
EMOZ_CODE = {"anger": "anger", "disgust": "disgust", "fear": "fear", "joy": "joy",
             "neutrality": "neutral", "sadness": "sadness", "surprise": "surprise"}


def list_recordings(name):
    """Sorted [(path relative to data/, emotion, speaker string)] for one corpus."""
    out = []
    if name == "cafe":
        for p in glob.glob(os.path.join(ML, "cafe", "**", "*.wav"), recursive=True):
            actor, code = os.path.basename(p)[:-4].split("-")[:2]
            out.append((p, CAFE_CODE[code], f"cafe_{actor}"))
    elif name == "subesco":
        for p in glob.glob(os.path.join(ML, "subesco", "SUBESCO", "*.wav")):
            f = os.path.basename(p)[:-4].split("_")           # G_NN_NAME_S_n_EMOTION_rep
            out.append((p, SUBESCO_CODE[f[5]], f"subesco_{f[0]}{f[1]}"))
    elif name == "emozionalmente":
        root = os.path.join(ML, "emozionalmente", "emozionalmente")
        with open(os.path.join(root, "metadata", "samples.csv"), encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                p = os.path.join(root, "audio", r["file_name"])
                if os.path.exists(p):
                    out.append((p, EMOZ_CODE[r["emotion_expressed"]], f"emoz_{r['actor'][:12]}"))
    else:
        raise ValueError(name)
    out = [(os.path.relpath(p, DATA), e, s) for p, e, s in out]
    return sorted(out)


def _speaker_ids(speakers, offset):
    uniq = sorted(set(speakers))
    m = {s: offset + i for i, s in enumerate(uniq)}
    return np.array([m[s] for s in speakers])


OFFSET = {"cafe": 20001, "subesco": 30001, "emozionalmente": 40001}   # no clash with 1-24, 1001-1091


def feature_path(name):
    return os.path.join(ML, f"features_{name}.npz")


def extract_features(name, n_jobs=16):
    from joblib import Parallel, delayed
    import train_mood as tm
    recs = list_recordings(name)
    feats = Parallel(n_jobs=n_jobs, batch_size=16)(delayed(tm._one)(os.path.join(DATA, p)) for p, _, _ in recs)
    keep = [i for i, f in enumerate(feats) if f is not None]
    print(f"{name}: {len(recs)} files, {len(recs) - len(keep)} unreadable/too short dropped")
    recs = [recs[i] for i in keep]
    feats = [feats[i] for i in keep]
    emo = np.array([e for _, e, _ in recs])
    np.savez(feature_path(name),
             plain=np.array([f["plain"] for f in feats]), graph=np.array([f["graph"] for f in feats]),
             both=np.array([f["both"] for f in feats]),
             mood=np.array([MOOD[e] for e in emo]), emotion=emo,
             actor=_speaker_ids([s for _, _, s in recs], OFFSET[name]),
             paths=np.array([p for p, _, _ in recs]), language=LANG[name])


def load(name):
    d = np.load(feature_path(name))
    return {k: d[k] for k in d.files}


def wavlm_path(name, tag):
    return os.path.join(ML, f"wavlm_{tag}_{name}.npz")


def extract_wavlm(name, tag):
    import wavlm_ser as w
    paths = load(name)["paths"]
    return w.extract(tag, paths=paths, out=wavlm_path(name, tag))


def neutral_mask(d):
    return d["emotion"] == "neutral"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", choices=CORPORA)
    ap.add_argument("--wavlm", nargs=2, metavar=("CORPUS", "TAG"))
    a = ap.parse_args()
    if a.features:
        extract_features(a.features)
    if a.wavlm:
        extract_wavlm(*a.wavlm)
