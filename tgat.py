"""
Temporal Graph Attention Network (Temporal GAT) for voice mood.

Each recording -> a sequence of graphs, one per 0.5 s window (0.25 s hop):
  * nodes  = the 15 voice features from mood_graph.NODES
  * node x = [mean, std, min, max, change] of that feature inside the window
  * edges  = fully connected; attention is LEARNED, with the window's measured
             feature correlation added as an edge bias
Model: node embedding (+ node identity) -> 2 multi-head GAT layers -> attention
readout per window -> bidirectional GRU over windows -> masked attention pooling
-> mood.

Evaluated exactly like train_mood.py (same speaker-independent 6-fold splits),
3 seeds, and compared/ensembled with the best SVM.

Run:  python tgat.py
"""

import glob
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mood_graph as mg  # noqa: E402

CACHE = os.path.join(HERE, "data", "windows_all.npz")
EPOCHS, SEEDS, BATCH = 40, (0, 1), 128
MODEL_OUT = os.path.join(HERE, "models", "tgat.pt")
RESULTS = os.path.join(HERE, "results_tgat.md")

WIN, HOP_W, T_MAX = 50, 25, 16          # frames (10 ms each): 0.5 s windows, 0.25 s hop, <= 4.25 s
N, D = len(mg.NODES), 5
DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ---------- data: recording -> sequence of window graphs ----------

def window_graphs(F):
    """F: (15, frames) -> X (T, 15, 5) node features, C (T, 15, 15) correlations, T."""
    Ff = mg._filled(F)
    starts = list(range(0, max(1, Ff.shape[1] - WIN + 1), HOP_W))[:T_MAX]
    X = np.zeros((T_MAX, N, D), np.float32)
    C = np.zeros((T_MAX, N, N), np.float32)
    for t, s in enumerate(starts):
        w = Ff[:, s:s + WIN]
        X[t] = np.stack([w.mean(1), w.std(1), w.min(1), w.max(1), w[:, -1] - w[:, 0]], 1)
        C[t] = mg._corr(w)
    return X, C, len(starts)


def windows_from_audio(y, sr=mg.SR):
    F, _ = mg.frame_features(y, sr)
    return None if F is None else window_graphs(F)


def _one(path):
    import librosa
    y, _ = librosa.load(path, sr=mg.SR)
    return windows_from_audio(y)


def load_data():
    """Window graphs for exactly the clips train_mood.py uses, in the same order."""
    import train_mood as tm
    ref = tm.load_features()
    if os.path.exists(CACHE):
        d = np.load(CACHE)
        d = {k: d[k] for k in d.files}
        if len(d["T"]) == len(ref["paths"]):
            return d
    paths = [os.path.join(tm.DATA, p) for p in ref["paths"]]
    print(f"Building window graphs for {len(paths)} recordings...")
    out = Parallel(n_jobs=-1)(delayed(_one)(p) for p in paths)
    assert all(o is not None for o in out), "clip lists out of sync with train_mood features"
    d = {"X": np.stack([o[0] for o in out]), "C": np.stack([o[1] for o in out]),
         "T": np.array([o[2] for o in out]), "mood": ref["mood"], "actor": ref["actor"],
         "dataset": ref["dataset"]}
    np.savez_compressed(CACHE, **d)
    return d


def _valid(X, T):
    """Only real (non-padding) windows: (sum T, 15, 5)."""
    return np.concatenate([X[i, :T[i]] for i in range(len(X))])


def norm_stats(X, T):
    v = _valid(X, T)
    return v.mean(0), v.std(0) + 1e-6


def personalise(X, T, groups):
    """Each speaker's node features z-scored against their own windows (their normal voice)."""
    Xn = np.zeros_like(X)
    for g in np.unique(groups):
        m = np.where(groups == g)[0]
        mu, sd = norm_stats(X[m], T[m])
        for i in m:
            Xn[i, :T[i]] = (X[i, :T[i]] - mu) / sd
    return Xn


# ---------- model ----------

class GATLayer(nn.Module):
    """Dense multi-head graph attention over the 15 feature nodes, with a correlation edge bias."""

    def __init__(self, h, heads=4, drop=0.2):
        super().__init__()
        self.heads, self.dk = heads, h // heads
        self.W = nn.Linear(h, h, bias=False)
        self.a_src = nn.Parameter(torch.randn(heads, self.dk) * 0.1)
        self.a_dst = nn.Parameter(torch.randn(heads, self.dk) * 0.1)
        self.edge = nn.Parameter(torch.ones(heads))         # how much measured correlation matters
        self.norm, self.drop = nn.LayerNorm(h), nn.Dropout(drop)
        self.last_attention = None

    def forward(self, x, corr):                              # x (B,T,N,h), corr (B,T,N,N)
        B, T, Nn, h = x.shape
        z = self.W(x).view(B, T, Nn, self.heads, self.dk)
        e = (z * self.a_src).sum(-1).unsqueeze(3) + (z * self.a_dst).sum(-1).unsqueeze(2)  # (B,T,N,N,H)
        e = Fn.leaky_relu(e, 0.2) + corr.abs().unsqueeze(-1) * self.edge
        att = self.drop(torch.softmax(e, dim=3))
        self.last_attention = att.detach()
        out = torch.einsum("btijh,btjhd->btihd", att, z).reshape(B, T, Nn, h)
        return self.norm(x + Fn.elu(out))


class TemporalGAT(nn.Module):
    def __init__(self, h=64, n_classes=4, drop=0.2):
        super().__init__()
        self.inp = nn.Linear(D, h)
        self.node_id = nn.Parameter(torch.randn(N, h) * 0.1)
        self.gat = nn.ModuleList([GATLayer(h, drop=drop), GATLayer(h, drop=drop)])
        self.node_pool = nn.Linear(h, 1)
        self.gru = nn.GRU(h, h, batch_first=True, bidirectional=True)
        self.time_pool = nn.Linear(2 * h, 1)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(2 * h, h), nn.ELU(),
                                  nn.Dropout(drop), nn.Linear(h, n_classes))

    def forward(self, X, C, T):
        x = self.inp(X) + self.node_id                       # (B,T,N,h)
        for layer in self.gat:
            x = layer(x, C)
        a = torch.softmax(self.node_pool(x), dim=2)          # which features matter in this window
        g = (a * x).sum(2)                                   # (B,T,h) graph embedding per window
        s, _ = self.gru(g)
        mask = torch.arange(X.shape[1], device=X.device)[None] < T[:, None]
        w = self.time_pool(s).squeeze(-1).masked_fill(~mask, -1e9)
        w = torch.softmax(w, 1).unsqueeze(-1)                # which moments matter
        return self.head((w * s).sum(1))


# ---------- training ----------

_gpu = {}


def _tensors(X, C, T, idx):
    """Index into GPU copies of the arrays (copied once, not every batch)."""
    key = (id(X), id(C), id(T))
    if _gpu.get("key") != key:
        _gpu.update(key=key, X=torch.tensor(X, device=DEV), C=torch.tensor(C, device=DEV),
                    T=torch.tensor(T, device=DEV))
    i = torch.as_tensor(idx, device=DEV)
    return _gpu["X"][i], _gpu["C"][i], _gpu["T"][i]


def predict_proba(model, X, C, T, bs=256):
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(X), bs):
            sl = slice(s, min(s + bs, len(X)))
            Xb, Cb, Tb = (torch.tensor(a[sl], device=DEV) for a in (X, C, T))
            out.append(torch.softmax(model(Xb, Cb, Tb), -1).cpu().numpy())
    return np.concatenate(out)


def train_one(X, C, T, y, tr, seed, epochs=EPOCHS, val=None, n_classes=4):
    """Train on indices tr. If val given, keep the epoch with best val macro-F1."""
    from sklearn.metrics import f1_score
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = TemporalGAT(n_classes=n_classes).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    counts = np.bincount(y[tr], minlength=n_classes)
    wts = torch.tensor(len(tr) / (n_classes * np.maximum(counts, 1)), dtype=torch.float32, device=DEV)
    yt = torch.tensor(y, device=DEV)
    best, best_state, best_ep = -1, None, epochs
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(tr)
        for s in range(0, len(perm), BATCH):
            idx = perm[s:s + BATCH]
            Xb, Cb, Tb = _tensors(X, C, T, idx)
            Xb = Xb + 0.05 * torch.randn_like(Xb)            # light noise augmentation
            loss = Fn.cross_entropy(model(Xb, Cb, Tb), yt[idx], weight=wts, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        if val is not None and (ep + 1) % 2 == 0:
            f1 = f1_score(y[val], predict_proba(model, X[val], C[val], T[val]).argmax(1), average="macro")
            if f1 > best:
                best, best_ep = f1, ep + 1
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_ep


def _norm_general(X, T, tr):
    mu, sd = norm_stats(X[tr], T[tr])
    Xn = np.zeros_like(X)
    for i in range(len(X)):
        Xn[i, :T[i]] = (X[i, :T[i]] - mu) / sd
    return Xn


def run_split(Xn, C, T, y, groups, tr, te, seeds=SEEDS):
    """Train on tr (holding out ~10% of its speakers for early stopping), predict te.
    Returns (seed-averaged probabilities for te, best epochs)."""
    spk = np.unique(groups[tr])
    val_spk = np.random.default_rng(0).choice(spk, size=max(2, len(spk) // 10), replace=False)
    inner, val = tr[~np.isin(groups[tr], val_spk)], tr[np.isin(groups[tr], val_spk)]
    probs, eps = [], []
    for seed in seeds:
        model, ep = train_one(Xn, C, T, y, inner, seed, val=val)
        probs.append(predict_proba(model, Xn[te], C[te], T[te]))
        eps.append(ep)
    return np.mean(probs, 0), eps


def cv_tgat(X, C, T, y, groups, personal):
    """Out-of-fold probabilities on the same speaker-independent folds as train_mood.py."""
    import train_mood as tm
    Xp = personalise(X, T, groups) if personal else None
    probs, eps = np.zeros((len(y), 4)), []
    for k, (tr, te) in enumerate(tm.folds(groups)):
        Xn = Xp if personal else _norm_general(X, T, tr)
        probs[te], e = run_split(Xn, C, T, y, groups, tr, te)
        eps += e
        print(f"   fold {k + 1}/6 done", flush=True)
    return probs, int(np.median(eps))


def _softmax(z):
    z = z - z.max(1, keepdims=True)
    return np.exp(z) / np.exp(z).sum(1, keepdims=True)


def svm_scores(Xs, y, tr, te):
    """Best SVM from train_mood.py; decision scores turned into probabilities for ensembling."""
    import train_mood as tm
    m = tm.make_models()["SVM"]().fit(Xs[tr], y[tr])
    return _softmax(m.decision_function(Xs[te]))


_live = None


def load_live():
    """Loads the saved 3-seed Temporal GAT ensembles (CPU is plenty for one clip)."""
    global _live
    if _live is None and os.path.exists(MODEL_OUT):
        b = torch.load(MODEL_OUT, map_location="cpu", weights_only=False)
        for base in ("general", "personal"):
            models = []
            for st in b[base]["states"]:
                m = TemporalGAT()
                m.load_state_dict(st)
                models.append(m.eval())
            b[base]["models"] = models
        _live = b
    return _live


def live_proba(audio, node_baseline=None):
    """Returns (probs, mode, window_vectors) for one utterance, or None.
    node_baseline: mood_graph.Baseline over 75-number window vectors (15 nodes x 5 stats)."""
    b = load_live()
    out = windows_from_audio(audio)
    if b is None or out is None:
        return None
    X, C, T = out
    v = X[:T].reshape(T, N * D)
    if node_baseline is not None and node_baseline.ready(min_n=60):   # ~10 voice messages of windows
        mode = "personal"
        Xn = node_baseline.normalise(v).reshape(T, N, D)
    else:
        mode = "general"
        Xn = (X[:T] - b["general"]["mu"]) / b["general"]["sd"]
    Xp = np.zeros((1, T_MAX, N, D), np.float32)
    Xp[0, :T] = Xn
    Xt, Ct, Tt = torch.tensor(Xp), torch.tensor(C[None]), torch.tensor([T])
    with torch.no_grad():
        probs = np.mean([torch.softmax(m(Xt, Ct, Tt), -1)[0].numpy() for m in b[mode]["models"]], 0)
    return probs, mode, v


def main():
    import train_mood as tm

    t0 = time.time()
    d = load_data()
    X, C, T, y, groups, ds = d["X"], d["C"], d["T"], d["mood"], d["actor"], d["dataset"]
    feats = tm.load_features()
    assert (feats["actor"] == groups).all() and (feats["mood"] == y).all(), "data out of sync"
    print(f"{len(y)} clips, {len(np.unique(groups))} speakers, device {DEV}", flush=True)
    rows, cross, keep = [], [], {}

    def add(table, label, base, yy, p, dd):
        f1, acc = tm.scores(yy, p.argmax(1))
        per = [tm.scores(yy[dd == k], p[dd == k].argmax(1))[0] if (dd == k).any() else None for k in (0, 1)]
        table.append((label, base, f1, acc, per))
        print(f"{base:9s} {label:22s} F1={f1:.3f} acc={acc:.3f}  [{time.time() - t0:.0f}s]", flush=True)
        return f1

    # 1. speaker-independent CV on the combined data
    for personal in (False, True):
        base = "personal" if personal else "general"
        Xs = tm.personalise(feats["both"], groups) if personal else feats["both"]
        print(f"CV, {base} baseline...", flush=True)
        g, ep = cv_tgat(X, C, T, y, groups, personal)
        s = np.zeros_like(g)
        for tr, te in tm.folds(groups):
            s[te] = svm_scores(Xs, y, tr, te)
        add(rows, "SVM (previous best)", base, y, s, ds)
        f1g = add(rows, "Temporal GAT", base, y, g, ds)
        f1x = add(rows, "Temporal GAT + SVM", base, y, (g + s) / 2, ds)
        keep[base] = {"epochs": ep, "f1_tgat": f1g, "f1_ensemble": f1x}

    # 2. cross-dataset, personal baseline: train on one corpus, test on the other
    Xp = personalise(X, T, groups)
    Xs = tm.personalise(feats["both"], groups)
    for a, b in ((0, 1), (1, 0)):
        tr, te = np.where(ds == a)[0], np.where(ds == b)[0]
        print(f"Cross-dataset {tm.DATASETS[a]} -> {tm.DATASETS[b]}...", flush=True)
        g, _ = run_split(Xp, C, T, y, groups, tr, te)
        s = svm_scores(Xs, y, tr, te)
        label = f"{tm.DATASETS[a]} -> {tm.DATASETS[b]}"
        for name, p in (("SVM", s), ("Temporal GAT", g), ("Temporal GAT + SVM", (g + s) / 2)):
            add(cross, name, label, y[te], p, ds[te])

    # 3. final models on everything, for the bot
    allidx = np.arange(len(y))
    bundle = {"config": {"WIN": WIN, "HOP_W": HOP_W, "T_MAX": T_MAX}, "cv": keep}
    for personal in (False, True):
        base = "personal" if personal else "general"
        mu = sd = None
        if personal:
            Xn = Xp
        else:
            mu, sd = norm_stats(X, T)
            Xn = _norm_general(X, T, allidx)
        states = [train_one(Xn, C, T, y, allidx, seed, epochs=keep[base]["epochs"])[0].state_dict()
                  for seed in SEEDS]
        bundle[base] = {"states": [{k: v.cpu() for k, v in st.items()} for st in states], "mu": mu, "sd": sd}
    torch.save(bundle, MODEL_OUT)

    def fmt(v):
        return "" if v is None else f"{v:.3f}"

    with open(RESULTS, "w", encoding="utf-8") as f:
        f.write(f"# Temporal GAT results (RAVDESS + CREMA-D)\n\n{len(y)} clips, "
                f"{len(np.unique(groups))} speakers, 4 moods (chance ≈ 0.25). Same speaker-independent "
                "6-fold splits as results.md. Early stopping uses ~10% of the *training* speakers, "
                f"never test speakers. {len(SEEDS)} seeds averaged.\n\n"
                "## Speaker-independent CV\n\n| Baseline | Model | Macro-F1 | Accuracy | F1 RAVDESS | F1 CREMA-D |\n"
                "|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r[1]} | {r[0]} | {r[2]:.3f} | {r[3]:.3f} | {fmt(r[4][0])} | {fmt(r[4][1])} |\n")
        f.write("\n## Cross-dataset (personal baseline)\n\n| Train -> Test | Model | Macro-F1 | Accuracy |\n"
                "|---|---|---|---|\n")
        for r in cross:
            f.write(f"| {r[1]} | {r[0]} | {r[2]:.3f} | {r[3]:.3f} |\n")
        f.write("\n**Model:** 15 voice-feature nodes per 0.5 s window, 5 statistics per node; 2 multi-head "
                "GAT layers with a learned correlation edge bias; attention readout over nodes; "
                "bidirectional GRU over windows; attention pooling over time.\n")
    print(f"\nSaved {MODEL_OUT}\nResults: {RESULTS}\nTotal {time.time() - t0:.0f}s")
    print("TGAT TRAINING FINISHED")


if __name__ == "__main__":
    main()
