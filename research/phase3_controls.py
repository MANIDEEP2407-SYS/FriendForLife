"""
Phase 3 sanity control: label-shuffle test for the WavLM head.

Training labels are randomly permuted (the features, calibration and evaluation clips are
unchanged), and predictions are scored against the TRUE labels. A pipeline without leakage
must then fall to chance level (4 classes: macro-F1 about 0.25 or below). Writes
research/results/phase3/controls.jsonl.
"""

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import calibration as cal  # noqa: E402
import phase3_run as p3  # noqa: E402
import wavlm_ser as w  # noqa: E402


def main(tag="base_plus", ks=(0, 20), seed=0, perm_seed=123):
    d, y, groups, ds, _ = p3.p2.load()
    E = p3.load_emb(tag, d)
    plan = cal.make_plan(groups, pool_size=p3.CFG["pool_size"], protocol="A", seed=seed)
    spk = p3.p2.eval_speakers(plan, p3.CFG["protocol_A_k"], "all", groups, ds)
    y_shuf = np.random.default_rng(perm_seed).permutation(y)
    for k in ks:
        idx, p, ep, _ = w.cv_calibrated(E, y_shuf, groups, k, plan, eval_speakers=spk, seed=seed,
                                        seeds=tuple(p3.CFG["model_seeds"]))
        rec = dict(id=f"shuffle_wavlm-{tag}_A_k{k}_s{seed}", control="training labels permuted "
                   f"(rng {perm_seed}); scored on true labels", model=f"WavLM-{tag}", k=k,
                   calib_seed=seed, n_eval=len(idx), median_best_epoch=ep, commit=p3.p2.commit(),
                   **p3.p2.metrics(y[idx], p.argmax(1), ds[idx]))
        os.makedirs(p3.OUT, exist_ok=True)
        with open(os.path.join(p3.OUT, "controls.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(rec["id"], f"F1={rec['macro_f1']:.3f} UAR={rec['uar']:.3f}", flush=True)


if __name__ == "__main__":
    main()
