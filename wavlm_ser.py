"""
WavLM baseline for the 4-mood task (Phase 3).

Frozen WavLM (Base+ or Large) -> per-layer mean+std pooled utterance embeddings, cached once
in data/wavlm_<tag>.npz (git-ignored). A small head learns a softmax-weighted sum over layers
plus an MLP, trained per fold on training speakers only, early-stopped on ~10% held-out
training speakers (same rule as tgat.py). Personalisation uses the same leak-free k-shot
calibration as train_mood.py / tgat.py (calibration.py), applied to the pooled embeddings.

Extraction:  python wavlm_ser.py --extract base_plus|large
Evaluation is driven by research/phase3_run.py.
"""

import argparse
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SR = 16000
CHECKPOINTS = {
    "base_plus": ("microsoft/wavlm-base-plus", "4c66d4806a428f2e922ccfa1a962776e232d487b"),
    "large": ("microsoft/wavlm-large", "c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c"),
}
HEAD = dict(hidden=256, dropout=0.2, lr=1e-3, weight_decay=1e-2, batch=128, epochs=30,
            label_smoothing=0.05, layer_mode="learned")   # layer_mode: learned|uniform|last (Phase 5)
SEEDS = (0, 1)


def cache_path(tag):
    return os.path.join(HERE, "data", f"wavlm_{tag}.npz")


# ---------------- extraction ----------------

def pool_hidden_states(hidden_states):
    """hidden_states: sequence of L tensors/arrays (1, frames, H) -> (L, 2H) float32:
    per layer, mean and (population) std over frames."""
    out = []
    for h in hidden_states:
        h = np.asarray(h.detach().float().cpu() if hasattr(h, "detach") else h, np.float32)[0]
        out.append(np.concatenate([h.mean(0), h.std(0)]))
    return np.stack(out)


def extract(tag, paths=None, device=None, out=None):
    """Embed every clip of data/features_all.npz (same order) with frozen WavLM."""
    import librosa
    import torch
    from transformers import AutoFeatureExtractor, WavLMModel
    import train_mood as tm
    repo, rev = CHECKPOINTS[tag]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    fe = AutoFeatureExtractor.from_pretrained(repo, revision=rev)
    model = WavLMModel.from_pretrained(repo, revision=rev).to(device).eval()
    if paths is None:
        paths = tm.load_features()["paths"]
    embs = []
    with torch.no_grad():
        for n, p in enumerate(paths):
            y, _ = librosa.load(os.path.join(HERE, "data", p), sr=SR)
            inp = fe(y, sampling_rate=SR, return_tensors="pt")
            res = model(inp["input_values"].to(device), output_hidden_states=True)
            embs.append(pool_hidden_states(res.hidden_states).astype(np.float16))
            if (n + 1) % 500 == 0:
                print(f"   {n + 1}/{len(paths)}", flush=True)
    emb = np.stack(embs)
    np.savez(out or cache_path(tag), emb=emb, paths=np.asarray(paths), repo=repo, revision=rev)
    return emb


def load_embeddings(tag):
    d = np.load(cache_path(tag))
    return d["emb"], d["paths"]


# ---------------- normalisation (leak-free) ----------------

def calibrate_split(E, groups, tr, plan, k, seed=0, neutral=None, shrink=None, mean_shrink=0.0,
                    dtype=np.float32):
    """E: (N, L, F) embeddings. Same protocol as train_mood.calibrate_split, on the flattened
    vector, in float32. k = 0 -> global z-score fitted on training clips only (the head needs
    standardised inputs; this uses no test information). Infeasible test speakers -> NaN.
    dtype=np.float16 (Phase 7) stores the result in half precision, as run_split does on the
    device anyway, and works in chunks to limit memory."""
    import calibration as cal
    import train_mood as tm
    shrink = tm.SHRINK if shrink is None else shrink
    groups = np.asarray(groups)
    shape = E.shape
    X = E.reshape(len(E), -1)
    if k == 0 and dtype == np.float16:
        s1, s2 = np.zeros(X.shape[1]), np.zeros(X.shape[1])
        for c in np.array_split(tr, max(1, len(tr) // 512)):
            s1 += X[c].astype(np.float64).sum(0)
        mu = s1 / len(tr)
        for c in np.array_split(tr, max(1, len(tr) // 512)):
            s2 += ((X[c].astype(np.float64) - mu) ** 2).sum(0)
        sd = np.sqrt(s2 / len(tr))
        sd[~(sd > 1e-8)] = 1.0
        Xn = np.empty(X.shape, np.float16)
        for i in range(0, len(X), 512):
            Xn[i:i + 512] = (X[i:i + 512].astype(np.float32) - mu.astype(np.float32)) / sd.astype(np.float32)
        return Xn.reshape(shape), {}
    if k == 0:
        Xt = X[tr].astype(np.float32)
        mu, sd = Xt.mean(0), Xt.std(0)
        sd[~(sd > 1e-8)] = 1.0
        return ((X.astype(np.float32) - mu) / sd).reshape(shape), {}
    tr_spk = np.unique(groups[tr])
    te_spk = np.setdiff1d(np.unique(groups), tr_spk)
    prior = (cal.prior_variance([X[groups == s].astype(np.float64) for s in tr_spk])
             if shrink else None)
    cal_sets = cal.train_calibration(groups, tr, k, plan.protocol, seed, neutral)
    missing = [s for s, c in cal_sets.items() if len(c) == 0]
    if missing:
        raise ValueError(f"training speakers without calibration clips: {missing}")
    cal_sets.update({s: plan.calibration(s, k) for s in te_spk})
    Xn = np.full(X.shape, np.nan, dtype)

    def apply(i, mu, sd):
        Xn[i] = cal.apply_stats(X[i].astype(np.float64), mu, sd)

    pmean = (np.mean([X[groups == s].astype(np.float64).mean(0) for s in tr_spk], 0)
             if mean_shrink else None)
    stats = cal.normalise(lambda idx: X[idx].astype(np.float64), apply, cal_sets, groups,
                          prior, shrink, pmean, mean_shrink)
    return Xn.reshape(shape), stats


# ---------------- head ----------------

def _torch():
    import torch
    import torch.nn as nn
    return torch, nn


def make_head(n_layers, n_feat, n_classes=4, hidden=None, dropout=None, n_extra=0):
    """n_extra > 0: early fusion, extra per-clip features concatenated after layer weighting."""
    hidden = HEAD["hidden"] if hidden is None else hidden
    dropout = HEAD["dropout"] if dropout is None else dropout
    torch, nn = _torch()

    class LayerWeightedHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer_mode = HEAD.get("layer_mode", "learned")
            if self.layer_mode == "learned":
                self.layer_logits = nn.Parameter(torch.zeros(n_layers))
            elif self.layer_mode == "uniform":
                self.register_buffer("layer_logits", torch.zeros(n_layers))
            elif self.layer_mode == "last":
                self.register_buffer("layer_logits", torch.full((n_layers,), -1e4).index_fill(0, torch.tensor([n_layers - 1]), 0.0))
            else:
                raise ValueError(self.layer_mode)
            if hidden == 0:                              # Phase 7: linear classifier
                self.mlp = nn.Sequential(nn.Dropout(dropout), nn.Linear(n_feat + n_extra, n_classes))
            else:
                self.mlp = nn.Sequential(nn.Dropout(dropout), nn.Linear(n_feat + n_extra, hidden), nn.ReLU(),
                                         nn.Dropout(dropout), nn.Linear(hidden, n_classes))

        def layer_weights(self):
            return torch.softmax(self.layer_logits, 0)

        def forward(self, x, g=None):               # x (B, L, F), g (B, n_extra) or None
            z = torch.einsum("l,blf->bf", self.layer_weights(), x)
            if g is not None:
                z = torch.cat([z, g], 1)
            return self.mlp(z)

    return LayerWeightedHead()


def _device():
    torch, _ = _torch()
    return "cuda" if torch.cuda.is_available() else "cpu"


def predict_proba(model, Xg, idx, bs=512, Gg=None):
    torch, _ = _torch()
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(idx), bs):
            b = torch.as_tensor(idx[s:s + bs], device=Xg.device)
            g = Gg[b].float() if Gg is not None else None
            out.append(torch.softmax(model(Xg[b].float(), g), -1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 4), np.float32)


def train_one(Xg, y, tr, seed, val=None, epochs=None, n_classes=4, Gg=None):
    """Xg: torch tensor (N, L, F) on the device (float16 ok). Trains on rows tr; if val is
    given, keeps the epoch with best val macro-F1. Returns (model, best_epoch)."""
    from sklearn.metrics import f1_score
    torch, nn = _torch()
    import torch.nn.functional as Fn
    epochs = HEAD["epochs"] if epochs is None else epochs
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = make_head(Xg.shape[1], Xg.shape[2], n_classes,
                      n_extra=0 if Gg is None else Gg.shape[1]).to(Xg.device)
    opt = torch.optim.AdamW(model.parameters(), lr=HEAD["lr"], weight_decay=HEAD["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    counts = np.bincount(y[tr], minlength=n_classes)
    wts = torch.tensor(len(tr) / (n_classes * np.maximum(counts, 1)), dtype=torch.float32,
                       device=Xg.device)
    yt = torch.as_tensor(y, device=Xg.device)
    best, best_state, best_ep = -1.0, None, epochs
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(tr)
        for s in range(0, len(perm), HEAD["batch"]):
            b = torch.as_tensor(perm[s:s + HEAD["batch"]], device=Xg.device)
            g = Gg[b].float() if Gg is not None else None
            loss = Fn.cross_entropy(model(Xg[b].float(), g), yt[b], weight=wts,
                                    label_smoothing=HEAD["label_smoothing"])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        if val is not None:
            f1 = f1_score(y[val], predict_proba(model, Xg, val, Gg=Gg).argmax(1), average="macro")
            if f1 > best:
                best, best_ep = f1, ep + 1
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_ep


def run_split(Xn, y, groups, tr, te, seeds=SEEDS, device=None, G=None):
    """Train on tr (holding out ~10% of its speakers, same rule as tgat.run_split), predict te.
    Returns (seed-averaged probabilities for te, best epochs, mean layer weights)."""
    torch, _ = _torch()
    spk = np.unique(groups[tr])
    val_spk = np.random.default_rng(0).choice(spk, size=max(2, len(spk) // 10), replace=False)
    inner, val = tr[~np.isin(groups[tr], val_spk)], tr[np.isin(groups[tr], val_spk)]
    # only rows of this split go to the device (NaN rows of infeasible speakers stay out)
    rows = np.concatenate([tr, te])
    Xg = torch.as_tensor(Xn[rows], dtype=torch.float16, device=device or _device())
    Gg = None if G is None else torch.as_tensor(G[rows], dtype=torch.float32, device=Xg.device)
    pos = {r: i for i, r in enumerate(rows)}
    loc = lambda a: np.array([pos[r] for r in a], dtype=np.int64)  # noqa: E731
    yl = y[rows]
    probs, eps, lw = [], [], []
    for seed in seeds:
        model, ep = train_one(Xg, yl, loc(inner), seed, val=loc(val), Gg=Gg)
        probs.append(predict_proba(model, Xg, loc(te), Gg=Gg))
        eps.append(ep)
        lw.append(model.layer_weights().detach().cpu().numpy())
    del Xg
    return np.mean(probs, 0), eps, np.mean(lw, 0)


def calibrate_extra(F, groups, tr, plan, k, seed=0, neutral=None, mean_shrink=0.0):
    """Per-clip extra features (early fusion) with the same protocol and draws as the embeddings:
    k > 0 -> train_mood.calibrate_split; k = 0 -> z-score fitted on training clips only."""
    import train_mood as tm
    if k == 0:
        mu, sd = F[tr].mean(0), F[tr].std(0)
        sd[~(sd > 1e-8)] = 1.0
        return ((F - mu) / sd).astype(np.float32)
    return tm.calibrate_split(F, groups, tr, plan, k, seed, neutral,
                              mean_shrink=mean_shrink)[0].astype(np.float32)


def cv_calibrated(E, y, groups, k, plan, splits=None, eval_speakers=None, seed=0, neutral=None,
                  seeds=SEEDS, device=None, extra=None, shrink=None, mean_shrink=0.0):
    """Probabilities on the common evaluation set (clips outside calibration pools).
    Returns (scored_idx, probs, median best epoch, mean layer weights over splits)."""
    import train_mood as tm
    groups = np.asarray(groups)
    if eval_speakers is None:
        eval_speakers = plan.feasible_speakers(k)
    eval_idx = plan.eval_indices(np.where(np.isin(groups, eval_speakers))[0])
    probs, done, eps, lws = np.zeros((len(y), 4)), np.zeros(len(y), bool), [], []
    for tr, te in (splits if splits is not None else tm.folds(groups)):
        te_eval = np.intersect1d(te, eval_idx)
        if len(te_eval) == 0:
            continue
        Xn, _ = calibrate_split(E, groups, tr, plan, k, seed, neutral, shrink, mean_shrink)
        G = None if extra is None else calibrate_extra(extra, groups, tr, plan, k, seed, neutral)
        probs[te_eval], e, lw = run_split(Xn, y, groups, tr, te_eval, seeds=seeds, device=device, G=G)
        done[te_eval] = True
        eps += e
        lws.append(lw)
    scored = eval_idx[done[eval_idx]]
    return (scored, probs[scored], int(np.median(eps)) if eps else 0,
            np.mean(lws, 0) if lws else np.zeros(E.shape[1]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", choices=sorted(CHECKPOINTS), required=True)
    a = ap.parse_args()
    import time
    t = time.time()
    e = extract(a.extract)
    print(f"saved {cache_path(a.extract)} {e.shape} in {time.time() - t:.0f}s")
