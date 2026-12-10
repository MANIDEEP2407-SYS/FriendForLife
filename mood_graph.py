"""
Stage 4 - Voice mood detection with feature-relationship graphs.

For one utterance:
  1. Track 15 acoustic features every 10 ms (pitch, loudness, jitter, shimmer, MFCCs ...).
  2. Build a graph: each feature is a node; edge weight = how strongly two features
     move together over time (correlation).
  3. Describe the graph (structure + centrality) and how it changes over time
     (temporal windows).
  4. Optionally compare against the person's own baseline (personal normalisation),
     because "loud" or "high-pitched" means different things for different people.

Only numbers are kept: raw audio is never saved.
"""

import os
import warnings

import networkx as nx
import numpy as np

warnings.filterwarnings("ignore")

SR = 16000
HOP = 160          # 10 ms
N_FFT = 512
WINDOW_S = 0.5     # temporal graph window

NODES = ["pitch", "jitter", "loudness", "shimmer", "zcr", "brightness", "bandwidth",
         "rolloff", "flatness", "mfcc1", "mfcc2", "mfcc3", "mfcc4", "mfcc5", "mfcc6"]

# Mood groups used by the bot (mapped from RAVDESS's 8 acted emotions)
MOODS = ["calm", "happy/excited", "sad/down", "stressed/upset"]
RAVDESS_TO_MOOD = {1: 0, 2: 0, 3: 1, 8: 1, 4: 2, 5: 3, 6: 3, 7: 3}
RAVDESS_NAMES = {1: "neutral", 2: "calm", 3: "happy", 4: "sad", 5: "angry",
                 6: "fearful", 7: "disgust", 8: "surprised"}

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "mood_model.joblib")


# ---------- 1. frame-level features ----------

def frame_features(y: np.ndarray, sr: int = SR):
    """Returns (F, extras): F is (15, n_frames) aligned at 10 ms hops."""
    import librosa

    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    y, _ = librosa.effects.trim(y, top_db=30)
    if len(y) < SR * 0.3:
        return None, None
    y = y / (np.abs(y).max() + 1e-9)  # loudness is judged relative, not by mic gain

    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP))
    rms = librosa.feature.rms(S=S, frame_length=N_FFT)[0]
    n = S.shape[1]

    f0 = librosa.yin(y, fmin=65, fmax=450, sr=SR, frame_length=1024, hop_length=HOP)[:n]
    voiced = rms > (0.1 * rms.max())
    f0 = np.where(voiced, f0, np.nan)
    jitter = np.abs(np.diff(f0, prepend=np.nan)) / f0
    shimmer = np.abs(np.diff(rms, prepend=rms[0])) / (rms + 1e-6)

    zcr = librosa.feature.zero_crossing_rate(y, frame_length=N_FFT, hop_length=HOP)[0][:n]
    cent = librosa.feature.spectral_centroid(S=S, sr=SR)[0]
    bw = librosa.feature.spectral_bandwidth(S=S, sr=SR)[0]
    roll = librosa.feature.spectral_rolloff(S=S, sr=SR)[0]
    flat = librosa.feature.spectral_flatness(S=S)[0]
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(
        librosa.feature.melspectrogram(S=S ** 2, sr=SR, n_mels=40)), n_mfcc=7)[1:7]

    F = np.vstack([f0, jitter, librosa.amplitude_to_db(rms), shimmer, zcr, cent, bw,
                   roll, flat, mfcc])
    onsets = librosa.onset.onset_detect(y=y, sr=SR, hop_length=HOP)
    dur = len(y) / SR
    extras = np.array([voiced.mean(), 1 - voiced.mean(), len(onsets) / dur, dur])
    return F, extras


# ---------- 2. plain features (the baseline approach) ----------

def plain_features(F, extras):
    return np.concatenate([np.nanmean(F, axis=1), np.nanstd(F, axis=1), extras])


# ---------- 3. graph features ----------

def _filled(F):
    G = F.copy()
    for i in range(G.shape[0]):
        row = G[i]
        med = np.nanmedian(row) if np.isfinite(row).any() else 0.0
        row[~np.isfinite(row)] = med
    return G


def _corr(F):
    with np.errstate(all="ignore"):
        C = np.corrcoef(F)
    return np.nan_to_num(C)


def build_graph(F, threshold: float = 0.3) -> nx.Graph:
    """Feature-relationship graph: nodes = features, edges = |correlation| >= threshold."""
    C = _corr(_filled(F))
    G = nx.Graph()
    G.add_nodes_from(NODES)
    for i in range(len(NODES)):
        for j in range(i + 1, len(NODES)):
            w = abs(C[i, j])
            if w >= threshold:
                G.add_edge(NODES[i], NODES[j], weight=w)
    return G


def graph_features(F):
    Ff = _filled(F)
    C = _corr(Ff)
    iu = np.triu_indices(len(NODES), 1)
    edges = C[iu]                                           # signed edge weights (105)

    G = build_graph(F)
    wdeg = [G.degree(n, weight="weight") for n in NODES]
    clust = list(nx.clustering(G, weight="weight").values())
    try:
        eig = nx.eigenvector_centrality_numpy(G, weight="weight") if G.number_of_edges() else {}
    except Exception:
        eig = {}
    eigv = [eig.get(n, 0.0) for n in NODES]
    struct = [nx.density(G), nx.number_connected_components(G)]

    # temporal graph: how node signals and relationships evolve across 0.5 s windows
    w = int(WINDOW_S * SR / HOP)
    nwin = max(1, Ff.shape[1] // w)
    means = np.array([Ff[:, k * w:(k + 1) * w].mean(axis=1) for k in range(nwin)])  # (nwin, 15)
    if nwin > 1:
        t = np.arange(nwin)
        slope = np.polyfit(t, means, 1)[0]
        tstd = means.std(axis=0)
    else:
        slope = tstd = np.zeros(len(NODES))
    half = Ff.shape[1] // 2
    drift = np.abs(_corr(Ff[:, :half]) - _corr(Ff[:, half:]))[iu].mean() if half > 20 else 0.0

    return np.concatenate([edges, wdeg, clust, eigv, struct, slope, tstd, [drift]])


def features(y, sr=SR):
    """Returns dict with 'plain', 'graph' and 'both' vectors, or None if too short."""
    F, extras = frame_features(y, sr)
    if F is None:
        return None
    p, g = plain_features(F, extras), graph_features(F)
    p, g = np.nan_to_num(p), np.nan_to_num(g)
    return {"plain": p, "graph": g, "both": np.concatenate([p, g])}


# ---------- 4. personal baseline (Welford running mean/variance) ----------

class Baseline:
    """How this particular person normally sounds. Stores only averages, never audio."""

    def __init__(self, state=None):
        state = state or {}
        self.n = state.get("n", 0)
        self.mean = np.array(state["mean"]) if "mean" in state else None
        self.m2 = np.array(state["m2"]) if "m2" in state else None

    def update(self, x):
        if self.mean is None or len(self.mean) != len(x):
            self.n, self.mean, self.m2 = 0, np.zeros_like(x), np.zeros_like(x)
        self.n += 1
        d = x - self.mean
        self.mean += d / self.n
        self.m2 += d * (x - self.mean)

    def ready(self, min_n=15):
        return self.mean is not None and self.n >= min_n

    def normalise(self, x):
        std = np.sqrt(self.m2 / max(1, self.n - 1)) + 1e-6
        return (x - self.mean) / std

    def state(self):
        if self.mean is None:
            return {"n": 0}
        return {"n": self.n, "mean": self.mean.tolist(), "m2": self.m2.tolist()}


# ---------- 5. live prediction ----------

_bundle = None


def load_model():
    global _bundle
    if _bundle is None and os.path.exists(MODEL_PATH):
        import joblib
        _bundle = joblib.load(MODEL_PATH)
    return _bundle


def analyse(audio, baseline: Baseline = None):
    """Returns (mood, confidence, details) or None. Uses the personal model once a
    baseline exists, otherwise the general one."""
    bundle = load_model()
    feats = features(audio, SR)
    if bundle is None or feats is None:
        return None
    x = feats[bundle["kind"]]
    if baseline is not None and baseline.ready() and "personal" in bundle:
        probs = bundle["personal"].predict_proba([baseline.normalise(x)])[0]
        mode = "personal"
    else:
        probs = bundle["general"].predict_proba([x])[0]
        mode = "general"
    k = int(np.argmax(probs))
    return MOODS[k], float(probs[k]), {"mode": mode, "probs": dict(zip(MOODS, probs.round(2))),
                                       "vector": x}


def describe_for_bot(result) -> str:
    """A cautious one-line hint for the language model."""
    if result is None:
        return ""
    mood, conf, d = result
    if conf < 0.45:
        return ""
    basis = "compared with how they usually sound" if d["mode"] == "personal" else "from general voice patterns"
    return (f"[Voice cue, automatic and often wrong: their voice may sound {mood} "
            f"({conf:.0%} confidence, {basis}). Use only as a gentle hint; never state it as fact. "
            f"If it conflicts with their words, trust their words.]")
