"""Phase 9: streaming simulation of the live mood reader (configs/phase9.json, section sim).

  python research/phase9_sim.py            -> results/phase9/sim.{json,md}
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import calibration as cal  # noqa: E402
import crosslingual as cl  # noqa: E402
import mood_graph as mg  # noqa: E402
import tgat  # noqa: E402
import train_mood as tm  # noqa: E402
from phase5_stats import macro_f1  # noqa: E402

CFG = json.load(open(os.path.join(HERE, "configs", "phase9.json")))["sim"]
P2 = json.load(open(os.path.join(HERE, "configs", "phase2.json")))
OUT = os.path.join(HERE, "results", "phase9")
ORDERS = CFG["order_seeds"]
MIN_GB, MIN_WIN, MIN_SHRUNK, K_TRAIN, N0, M0 = 15, 60, 2, 15, 5.0, 5.0


def stream(groups, rows, seed):
    """[(clip, earlier clips of the same speaker in arrival order)] for the given clips."""
    out = []
    for s in np.unique(groups[rows]):
        idx = rows[groups[rows] == s]
        order = np.random.default_rng([seed, int(s)]).permutation(idx)
        out += [(int(c), order[:i]) for i, c in enumerate(order)]
    return out


def welford(rows):
    """Same numbers as mood_graph.Baseline.normalise."""
    return rows.mean(0), np.sqrt(rows.var(0) * len(rows) / max(1, len(rows) - 1)) + 1e-6


def win_rows(X, T, idx):
    return np.concatenate([X[i, :T[i]].reshape(T[i], -1) for i in idx])


def norm_win(X, T, i, mu, sd):
    x = np.zeros_like(X[i])
    x[:T[i]] = (X[i, :T[i]].reshape(T[i], -1) - mu).reshape(T[i], *X.shape[2:]) / sd.reshape(X.shape[2:])
    return x


def live_rows(V, X, T, st, scheme, prior=None):
    """Normalised features of every streamed clip. mask False = the general model is used."""
    Vn, Xn = np.zeros((len(st), V.shape[1])), np.zeros((len(st), *X.shape[1:]), np.float32)
    mv, mx = np.zeros(len(st), bool), np.zeros(len(st), bool)
    for j, (c, past) in enumerate(st):
        if scheme == "deployed":
            if len(past) >= MIN_GB:
                mu, sd = welford(V[past])
                Vn[j], mv[j] = (V[c] - mu) / sd, True
            if len(past) and T[past].sum() >= MIN_WIN:
                mu, sd = welford(win_rows(X, T, past))
                Xn[j], mx[j] = norm_win(X, T, c, mu, sd), True
        elif len(past) >= MIN_SHRUNK:
            mu, sd = cal.fit_stats(V[past], prior["vv"], N0, prior["vm"], M0)
            Vn[j], mv[j] = (V[c] - mu) / sd, True
            mu, sd = cal.fit_stats(win_rows(X, T, past), prior["xv"], N0, prior["xm"], M0 * prior["wpc"])
            Xn[j], mx[j] = norm_win(X, T, c, mu, sd), True
    return Vn, mv, Xn, mx


def priors(V, X, T, groups, tr):
    spk = [tr[groups[tr] == s] for s in np.unique(groups[tr])]
    return dict(vv=cal.prior_variance([V[i] for i in spk]), vm=np.mean([V[i].mean(0) for i in spk], 0),
                xv=cal.prior_variance([win_rows(X, T, i) for i in spk]),
                xm=np.mean([win_rows(X, T, i).mean(0) for i in spk], 0), wpc=float(T[tr].mean()))


def fit_predict_tgat(Xtr, C, T, y, groups, tr, Xte, cte):
    """Train on tr; predict rows Xte, whose graphs and lengths are those of clips cte."""
    n = len(Xtr)
    te = np.arange(n, n + len(cte))
    XX, CC, TT = np.concatenate([Xtr, Xte]), np.concatenate([C, C[cte]]), np.concatenate([T, T[cte]])
    return tgat.run_split(XX, CC, TT, np.concatenate([y, y[cte]]),
                          np.concatenate([groups, groups[cte]]), tr, te, seeds=P2["tgat_model_seeds"])[0]


def english(d, X, C, T):
    V, y, g = d["both"], d["mood"], d["actor"]
    make = tm.make_models()["GradBoost"]
    plan = cal.make_plan(g, pool_size=20, protocol="A", seed=0)
    P = {(s, m): [] for s in ("general", "deployed", "shrunk") for m in ("gb", "tgat")}
    meta = []
    t0 = time.time()
    for f, (tr, te) in enumerate(tm.folds(g)):
        sts = [(o, *x) for o in ORDERS for x in stream(g, te, o)]
        st = [(c, p) for _, c, p in sts]
        c = np.array([x[0] for x in st])
        meta += [(o, cc, len(p)) for o, cc, p in sts]
        pg = make().fit(V[tr], y[tr]).predict_proba(V[c])
        Xg = tgat._norm_general(X, T, tr)
        pt = fit_predict_tgat(Xg, C, T, y, g, tr, Xg[c], c)
        P["general", "gb"].append(pg)
        P["general", "tgat"].append(pt)
        pr = priors(V, X, T, g, tr)
        for scheme in ("deployed", "shrunk"):
            if scheme == "deployed":
                Vt, Xt = tm.personalise_transductive(V, g), tgat.personalise_transductive(X, T, g)
            else:
                Vt, _ = tm.calibrate_split(V, g, tr, plan, K_TRAIN, 0, mean_shrink=M0)
                Xt, _ = tgat.calibrate_split(X, T, g, tr, plan, K_TRAIN, 0, mean_shrink=M0)
            # only TRAINING speakers are read from Vt / Xt; test rows come from the stream
            Vn, mv, Xn, mx = live_rows(V, X, T, st, scheme, pr)
            a = make().fit(Vt[tr], y[tr]).predict_proba(Vn)
            b = fit_predict_tgat(np.nan_to_num(Xt).astype(np.float32), C, T, y, g, tr, Xn, c)
            P[scheme, "gb"].append(np.where(mv[:, None], a, pg))
            P[scheme, "tgat"].append(np.where(mx[:, None], b, pt))
        print(f"fold {f + 1}/6 [{time.time() - t0:.0f}s]", flush=True)
    P = {k: np.concatenate(v) for k, v in P.items()}
    for s in ("general", "deployed", "shrunk"):
        P[s, "fused"] = (P[s, "gb"] + P[s, "tgat"]) / 2
    return P, np.array(meta)


def unseen(d, X, C, T, corpus):
    """The saved deployed models on speakers and corpora they were never trained on."""
    import torch
    b, t = mg.load_model(), tgat.load_live()
    V, rows = d["both"], np.where(d["corpus"] == cl.CORPORA.index(corpus))[0]
    sts = [(o, *x) for o in ORDERS for x in stream(d["actor"], rows, o)]
    st = [(c, p) for _, c, p in sts]
    c = np.array([x[0] for x in st])
    Vn, mv, Xn, mx = live_rows(V, X, T, st, "deployed")

    def net(models, Z):
        return np.mean([tgat.predict_proba(m.to(tgat.DEV), Z, C[c], T[c]) for m in models], 0)
    Xg = np.zeros_like(Xn)
    for j, i in enumerate(c):
        Xg[j, :T[i]] = (X[i, :T[i]] - t["general"]["mu"]) / t["general"]["sd"]
    assert isinstance(Xg, np.ndarray) and torch is not None
    gb = np.where(mv[:, None], b["personal"].predict_proba(Vn), b["general"].predict_proba(V[c]))
    tg = np.where(mx[:, None], net(t["personal"]["models"], Xn), net(t["general"]["models"], Xg))
    return {("deployed", "fused"): (gb + tg) / 2}, np.array([(o, cc, len(p)) for o, cc, p in sts])


def metrics(p, y, meta):
    o, n = meta[:, 0], meta[:, 2]
    yy, pred, conf = y[meta[:, 1]], p.argmax(1), p.max(1)

    def f1(q):
        return float(np.mean([tm.full_metrics(yy[q & (o == s)], pred[q & (o == s)])["macro_f1"] for s in ORDERS]))
    allq = np.ones(len(p), bool)
    bins = np.minimum((conf * 10).astype(int), 9)
    ok = pred == yy
    ece = sum((bins == b).mean() * abs(conf[bins == b].mean() - ok[bins == b].mean())
              for b in range(10) if (bins == b).any())
    hint = conf >= 0.45
    r = dict(macro_f1=f1(allq), uar=tm.full_metrics(yy, pred)["uar"], accuracy=float(ok.mean()),
             ece=float(ece), hint_rate=float(hint.mean()), hint_precision=float(ok[hint].mean()))
    for name, q in (("0-14", n < 15), ("15-29", (n >= 15) & (n < 30)), ("30+", n >= 30)):
        r[f"f1_{name}"] = f1(q) if q.sum() > 50 else None
    r["hint_precision_by_mood"] = {m: float(ok[hint & (pred == k)].mean()) if (hint & (pred == k)).any() else None
                                   for k, m in enumerate(mg.MOODS)}
    return r


def paired(pa, pb, y, groups, meta, n_boot=2000, n_perm=5000, seed=2029):
    rng = np.random.default_rng(seed)
    spk, pos = np.unique(groups[meta[:, 1]], return_inverse=True)
    a, b, yy = pa.argmax(1), pb.argmax(1), y[meta[:, 1]]
    qs = [meta[:, 0] == s for s in ORDERS]

    def diff(a, b, w=None):
        return np.mean([macro_f1(yy[q], a[q], None if w is None else w[q])
                        - macro_f1(yy[q], b[q], None if w is None else w[q]) for q in qs])
    d = diff(a, b)
    boot = [diff(a, b, np.bincount(rng.choice(len(spk), len(spk)), minlength=len(spk)).astype(float)[pos])
            for _ in range(n_boot)]
    perm = []
    for _ in range(n_perm):
        f = (rng.random(len(spk)) < 0.5)[pos]
        perm.append(diff(np.where(f, b, a), np.where(f, a, b)))
    return dict(delta=float(d), ci=[float(x) for x in np.percentile(boot, [2.5, 97.5])],
                p=float((1 + np.sum(np.abs(perm) >= abs(d) - 1e-12)) / (n_perm + 1)))


def main():
    os.makedirs(os.path.join(OUT, "preds"), exist_ok=True)
    tgat.EPOCHS = P2["tgat_epochs"]
    d = cl.load_base()
    X, C, T = cl.load_windows(d)
    e = np.isin(d["corpus"], [0, 1])
    assert e[:e.sum()].all()
    de = {k: d[k][e] for k in ("both", "mood", "actor", "corpus")}
    P, meta = english(de, X[e], C[e], T[e])
    np.savez_compressed(os.path.join(OUT, "preds", "sim.npz"), meta=meta,
                        **{"_".join(k): v.astype(np.float32) for k, v in P.items()})
    res = {"english": {f"{s}/{m}": metrics(p, de["mood"], meta) for (s, m), p in P.items()},
           "primary": paired(P["shrunk", "fused"], P["deployed", "fused"], de["mood"], de["actor"], meta),
           "unseen": {}}
    for corpus in ("cafe", "subesco", "emozionalmente"):
        p, m = unseen(d, X, C, T, corpus)
        res["unseen"][corpus] = metrics(p["deployed", "fused"], d["mood"], m)
    json.dump(res, open(os.path.join(OUT, "sim.json"), "w"), indent=1)
    h = ["macro_f1", "f1_0-14", "f1_15-29", "f1_30+", "accuracy", "ece", "hint_rate", "hint_precision"]
    L = ["# Phase 9 live-baseline simulation (generated by `research/phase9_sim.py`)\n",
         "| setting | " + " | ".join(h) + " |", "|---" * (len(h) + 1) + "|"]
    for n, r in [*res["english"].items(), *[(f"saved bot models on {c}", r) for c, r in res["unseen"].items()]]:
        L.append(f"| {n} | " + " | ".join("—" if r[k] is None else f"{r[k]:.3f}" for k in h) + " |")
    L.append(f"\nPrimary, fused shrunk vs deployed: {json.dumps(res['primary'])}\n")
    open(os.path.join(OUT, "sim.md"), "w", encoding="utf-8").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
