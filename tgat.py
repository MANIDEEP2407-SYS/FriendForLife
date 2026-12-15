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

Run:  python tgat.py                  (leak-free evaluation; add --export to rewrite models/tgat.pt)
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
RESULTS = os.path.join(HERE, "research", "results", "tgat_leakfree.json")  # results_tgat.md = historical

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


def personalise_transductive(X, T, groups):
    """LEGACY, LEAKY - kept only to reproduce historical results (research/PHASE0_AUDIT.md, L1).
    Each speaker's node features z-scored against ALL their windows, including evaluated clips.
    Use `calibrate_split` for any reported result."""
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
    # Identity check on the arrays themselves (holding references), not id(): a freed array's
    # id can be reused by the next fold's array, which would silently serve stale data.
    src = _gpu.get("src")
    if src is None or src[0] is not X or src[1] is not C or src[2] is not T:
        _gpu.update(src=(X, C, T), X=torch.tensor(X, device=DEV), C=torch.tensor(C, device=DEV),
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


def cv_tgat_legacy(X, C, T, y, groups, personal):
    """LEGACY (leaky when personal=True). Out-of-fold probabilities, historical protocol."""
    import train_mood as tm
    Xp = personalise_transductive(X, T, groups) if personal else None
    probs, eps = np.zeros((len(y), 4)), []
    for k, (tr, te) in enumerate(tm.folds(groups)):
        Xn = Xp if personal else _norm_general(X, T, tr)
        probs[te], e = run_split(Xn, C, T, y, groups, tr, te)
        eps += e
        print(f"   fold {k + 1}/6 done", flush=True)
    return probs, int(np.median(eps))


def calibrate_split(X, T, groups, tr, plan, k, seed=0, neutral=None, shrink=None, mean_shrink=0.0):
    """Window-level version of train_mood.calibrate_split (same protocol, same plan).

    k = 0 -> general normalisation fitted on training clips only (original 'general').
    k > 0 -> each speaker z-scored with statistics of the valid windows of its k calibration
    clips only (training speakers: matched k-shot draw; test speakers: first k of their pool).
    Test speakers whose pool is too small get NaN windows so they cannot be scored.
    mean_shrink (Phase 7, default off) is in CLIPS, as in train_mood.calibrate_split, and is
    converted to windows with the mean number of windows per training clip."""
    import calibration as cal
    import train_mood as tm
    shrink = tm.SHRINK if shrink is None else shrink
    if k == 0:
        return _norm_general(X, T, tr), {}
    groups = np.asarray(groups)
    tr_spk = np.unique(groups[tr])
    te_spk = np.setdiff1d(np.unique(groups), tr_spk)

    def rows_of(idx):
        return _valid(X[idx], T[idx]).reshape(-1, N * D)

    prior = cal.prior_variance([rows_of(np.where(groups == s)[0]) for s in tr_spk]) if shrink else None
    cal_sets = cal.train_calibration(groups, tr, k, plan.protocol, seed, neutral)
    missing = [s for s, c in cal_sets.items() if len(c) == 0]
    if missing:
        raise ValueError(f"training speakers without calibration clips: {missing}")
    cal_sets.update({s: plan.calibration(s, k) for s in te_spk})
    Xn = np.zeros_like(X)

    def apply(i, mu, sd):
        Xn[i, :T[i]] = (X[i, :T[i]] - mu.reshape(N, D)) / sd.reshape(N, D)

    pmean, m0 = None, 0.0
    if mean_shrink:
        pmean = np.mean([rows_of(np.where(groups == s)[0]).mean(0) for s in tr_spk], 0)
        m0 = mean_shrink * float(np.mean(T[tr]))
    stats = cal.normalise(rows_of, apply, cal_sets, groups, prior, shrink, pmean, m0)
    for s in set(np.unique(groups)) - set(stats):
        Xn[groups == s] = np.nan
    return Xn.astype(np.float32), stats


def cv_tgat_calibrated(X, C, T, y, groups, k, plan, splits=None, eval_speakers=None,
                       seed=0, neutral=None, seeds=SEEDS):
    """Probabilities on the common evaluation set (clips outside calibration pools).
    Returns (eval_idx, probs for eval_idx, median best epoch)."""
    import train_mood as tm
    groups = np.asarray(groups)
    if eval_speakers is None:
        eval_speakers = plan.feasible_speakers(k)
    eval_idx = plan.eval_indices(np.where(np.isin(groups, eval_speakers))[0])
    probs, done, eps = np.zeros((len(y), 4)), np.zeros(len(y), bool), []
    splits = splits if splits is not None else tm.folds(groups)
    for n, (tr, te) in enumerate(splits):
        te_eval = np.intersect1d(te, eval_idx)
        if len(te_eval) == 0:
            continue
        Xn, _ = calibrate_split(X, T, groups, tr, plan, k, seed, neutral)
        probs[te_eval], e = run_split(Xn, C, T, y, groups, tr, te_eval, seeds=seeds)
        done[te_eval] = True
        eps += e
        print(f"   split {n + 1}/{len(splits)} done", flush=True)
    scored = eval_idx[done[eval_idx]]
    return scored, probs[scored], int(np.median(eps)) if eps else 0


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


def main(export=False, k=None, seed=0):
    """Leakage-free evaluation (Phase 1 protocol), same calibration plan and evaluation clips as
    train_mood.main. Models are only rewritten with --export."""
    import json
    import calibration as cal
    import train_mood as tm

    k = tm.K_DEFAULT if k is None else k
    t0 = time.time()
    d = load_data()
    X, C, T, y, groups, ds = d["X"], d["C"], d["T"], d["mood"], d["actor"], d["dataset"]
    feats = tm.load_features()
    assert (feats["actor"] == groups).all() and (feats["mood"] == y).all(), "data out of sync"
    plan = cal.make_plan(groups, pool_size=tm.POOL_SIZE, protocol="A", seed=seed)
    print(f"{len(y)} clips, {len(np.unique(groups))} speakers, device {DEV}, k={k}", flush=True)
    rows, cross, keep = [], [], {}

    def add(table, label, base, idx, p, **extra):
        m = tm.full_metrics(y[idx], p.argmax(1))
        m.update(model=label, baseline=base, n_eval=len(idx), **extra)
        table.append(m)
        print(f"{base:13s} {label:20s} F1={m['macro_f1']:.3f} UAR={m['uar']:.3f}  "
              f"[{time.time() - t0:.0f}s]", flush=True)
        return m["macro_f1"]

    def svm_probs(kk, splits, idx):
        s = np.zeros((len(y), 4))
        for tr, te in splits:
            te_eval = np.intersect1d(te, idx)
            if len(te_eval) == 0:
                continue
            Xs, _ = tm.calibrate_split(feats["both"], groups, tr, plan, kk, seed)
            s[te_eval] = svm_scores(Xs, y, tr, te_eval)
        return s[idx]

    for kk, base in ((0, "general"), (k, f"personal k={k}")):
        print(f"CV, {base}...", flush=True)
        idx, g, ep = cv_tgat_calibrated(X, C, T, y, groups, kk, plan, seed=seed)
        s = svm_probs(kk, tm.folds(groups), idx)
        add(rows, "SVM", base, idx, s)
        f1g = add(rows, "Temporal GAT", base, idx, g)
        f1x = add(rows, "Temporal GAT + SVM", base, idx, (g + s) / 2)
        keep[kk] = {"epochs": ep, "f1_tgat": f1g, "f1_ensemble": f1x}

    for a, b in ((0, 1), (1, 0)):
        split = [(np.where(ds == a)[0], np.where(ds == b)[0])]
        for kk, base in ((0, "general"), (k, f"personal k={k}")):
            idx, g, _ = cv_tgat_calibrated(X, C, T, y, groups, kk, plan, splits=split, seed=seed)
            s = svm_probs(kk, split, idx)
            for name, p in (("SVM", s), ("Temporal GAT", g), ("Temporal GAT + SVM", (g + s) / 2)):
                add(cross, name, base, idx, p, train=tm.DATASETS[a], test=tm.DATASETS[b])

    os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
    with open(RESULTS, "w", encoding="utf-8") as f:
        json.dump({"cv": rows, "cross": cross, "seeds": list(SEEDS), "calibration": plan.metadata(k),
                   "seconds": time.time() - t0}, f, indent=1)

    if export:  # live models for the bot; personal = matched 15-clip calibration (live baseline)
        allidx = np.arange(len(y))
        bundle = {"config": {"WIN": WIN, "HOP_W": HOP_W, "T_MAX": T_MAX}, "cv": keep}
        for kk, base in ((0, "general"), (15, "personal")):
            Xn, _ = calibrate_split(X, T, groups, allidx, plan, kk, seed)
            mu = sd = None
            if kk == 0:
                mu, sd = norm_stats(X, T)
            ep = keep[0 if kk == 0 else k]["epochs"]
            states = [train_one(Xn, C, T, y, allidx, sd_, epochs=ep)[0].state_dict() for sd_ in SEEDS]
            bundle[base] = {"states": [{a: v.cpu() for a, v in st.items()} for st in states],
                            "mu": mu, "sd": sd}
        torch.save(bundle, MODEL_OUT)
        print(f"Saved {MODEL_OUT}")
    print(f"Results: {RESULTS}\nTotal {time.time() - t0:.0f}s")
    print("TGAT TRAINING FINISHED")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true", help="also rewrite models/tgat.pt")
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    main(export=a.export, k=a.k, seed=a.seed)
