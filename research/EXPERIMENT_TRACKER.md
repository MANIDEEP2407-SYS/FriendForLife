# Experiment tracker

| ID | Phase | Description | Data | Split | Seeds | Model(s) | Status | Main result | Commit | Output |
|---|---|---|---|---|---|---|---|---|---|---|
| EXP-000c | 0 | Feature-cache consistency: 200 random clips re-extracted vs `features_all.npz` | RAVDESS+CREMA-D | n/a | rng 0 | n/a | Done | max rel. diff 7.0e-4; 197/200 < 1e-4 | `62e2eef` | `results/phase0_cache_check.json` |
| EXP-000a | 0 | Reproduce `train_mood.py` CV + cross-corpus (historical, leaky) | RAVDESS+CREMA-D, 8882 clips, 4 moods | GroupKFold(6) on speaker, 1 partition | deterministic (GB rs=0) | SVM, GradBoost × plain/graph/both × general/personal | Done, reproduced exactly | best 0.676 macro-F1 (both/personal†/GB) | `62e2eef` | `results/phase0_train_mood.json`, `logs/phase0_svm.log` (≈7 min) |
| EXP-000b | 0 | Reproduce `tgat.py` CV (historical, leaky) | same | same | 0, 1 | TGAT, SVM, TGAT+SVM × general/personal | Done, reproduced exactly | 0.686 macro-F1 (personal† TGAT+SVM) | `62e2eef` | `results/phase0_tgat.json`, `logs/phase0_tgat.log` (≈10 min on GPU) |
| — | 0 | Reproduce `tgat.py` cross-corpus and final-model export | | | | | Not re-run (exports models; numbers in `results_tgat.md`) | | | |
| EXP-001 | 1 | Smoke run of leak-free pipeline (not a reported result) | RAVDESS+CREMA-D | GroupKFold(6); common eval set A 6582 / B 7699 clips | calib seed 0; TGAT seed 0, 6 epochs, fold 1 | SVM on both, k∈{0,2,20} (A), {0,2,4} (B); TGAT 1 fold | Done (smoke) | A: k0 0.595, k2 0.534, k20 0.648; B: k0 0.538, k2 0.518, k4 0.525 macro-F1 | `336930f` | `results/phase1_smoke.json`, `logs/phase1_smoke.log` |
| EXP-002 | 2 | Leak-free grid: plain/graph/both × SVM/GradBoost; Protocol A k∈{0,2,5,10,20}, B k∈{0,2,4}, B CREMA-only k∈{0,10}; leaky reference on same clips; cross-corpus (both) k∈{0,2,5,10,20}; TGAT / SVM / TGAT+SVM on A, B, B-CREMA | RAVDESS+CREMA-D | GroupKFold(6) on speaker, 1 partition; common eval set A 6582 / B 7699 / B-CREMA 6355 clips | calibration 0,1,2; TGAT model 0,1 | SVM, GradBoost, TGAT, TGAT+SVM | Done (366 records, no errors) | A k20: TGAT+SVM 0.672±0.006, SVM both 0.644±0.005 vs leaky 0.669; k2 hurts every model | `3d07453` | `results/phase2/`, `logs/phase2_*.log` (CPU ≈1 h, TGAT ≈2.9 h on GPU) |
| EXP-003 | 3 | Frozen WavLM (Base+, Large) + learned layer weighting + MLP head; same grid and clips as EXP-002 (CV A/B/B-CREMA, cross-corpus) | RAVDESS+CREMA-D | as EXP-002 (asserted identical scored clips) | calibration 0,1,2; head 0,1 | WavLM Base+ / Large | Done (120 records, no errors) | A k20: Large 0.849±0.004, Base+ 0.830±0.004 (vs TGAT+SVM 0.672) | see `RESEARCH_LOG.md` | `results/phase3/`, `logs/phase3_*.log` (extraction 7 + 29 min; grids ≈1.5 h on GPU) |
| EXP-003c | 3 | Label-shuffle control: WavLM Base+, training labels permuted, scored on true labels | same | A, calib seed 0 | head 0,1 | WavLM Base+ | Done | macro-F1 0.231 (k0), 0.248 (k20) = chance | see `RESEARCH_LOG.md` | `results/phase3/controls.jsonl` |

Commit hashes: the `62e2eef` hash is recorded in `RESEARCH_LOG.md` once pushed
(a commit cannot contain its own hash).

Environment: Python 3.12.10, torch 2.11.0+cu128 (CUDA), scikit-learn 1.10.0, numpy 2.5.5, librosa 1.0.1, Windows 11.
