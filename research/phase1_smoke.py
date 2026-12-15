"""
Phase 1 smoke test on real data: does the leakage-free pipeline run end to end?

Not a reported experiment (Phase 2 runs the full grid with multiple seeds). Runs:
  * SVM on 'both' features, Protocol A, k in {0, 2, 20}, calibration seed 0, 6-fold CV
  * SVM, Protocol B (neutral-only), k in {0, 2, 4}
  * one TGAT fold, 1 seed, 6 epochs, k = 20 (pipeline check only)
Output: research/results/phase1_smoke.json
"""

import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import calibration as cal  # noqa: E402
import train_mood as tm  # noqa: E402

t0 = time.time()
d = tm.load_features()
y, groups = d["mood"], d["actor"]
neutral = tm.neutral_mask(d)
svm = tm.make_models()["SVM"]
out = {"svm": []}

for protocol in ("A", "B"):
    plan = cal.make_plan(groups, pool_size=tm.POOL_SIZE, protocol=protocol, seed=0,
                         neutral=neutral if protocol == "B" else None)
    ks = (0, 2, 20) if protocol == "A" else (0, 2, 4)
    spk = plan.feasible_speakers(max(ks))          # same speakers and clips for every k
    for k in ks:
        idx, pred = tm.evaluate_calibrated(d["both"], y, groups, svm, k, plan,
                                           eval_speakers=spk, neutral=neutral)
        m = tm.full_metrics(y[idx], pred)
        m.update(protocol=protocol, k=k, n_eval=len(idx), n_speakers=len(spk))
        out["svm"].append(m)
        print(f"Protocol {protocol} k={k:2d}  n={len(idx)}  F1={m['macro_f1']:.3f}  "
              f"UAR={m['uar']:.3f}  acc={m['accuracy']:.3f}  [{time.time() - t0:.0f}s]", flush=True)

import tgat  # noqa: E402

w = tgat.load_data()
plan = cal.make_plan(groups, pool_size=tm.POOL_SIZE, protocol="A", seed=0)
tr, te = tm.folds(groups)[0]
te_eval = np.intersect1d(te, plan.eval_indices(te))
Xn, stats = tgat.calibrate_split(w["X"], w["T"], groups, tr, plan, 20)
assert np.isfinite(Xn[te_eval]).all() and len(stats) == len(np.unique(groups))
model, _ = tgat.train_one(Xn, w["C"], w["T"], y, tr, seed=0, epochs=6)
p = tgat.predict_proba(model, Xn[te_eval], w["C"][te_eval], w["T"][te_eval])
m = tm.full_metrics(y[te_eval], p.argmax(1))
out["tgat_fold1_6epochs"] = {"macro_f1": m["macro_f1"], "n_eval": len(te_eval)}
print(f"TGAT fold 1, 6 epochs, k=20: F1={m['macro_f1']:.3f} n={len(te_eval)} "
      f"[{time.time() - t0:.0f}s]")

os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
with open(os.path.join(HERE, "results", "phase1_smoke.json"), "w") as f:
    json.dump(out, f, indent=1)
