# Experiment tracker

| ID | Phase | Description | Data | Split | Seeds | Model(s) | Status | Main result | Commit | Output |
|---|---|---|---|---|---|---|---|---|---|---|
| EXP-000c | 0 | Feature-cache consistency: 200 random clips re-extracted vs `features_all.npz` | RAVDESS+CREMA-D | n/a | rng 0 | n/a | Done | max rel. diff 7.0e-4; 197/200 < 1e-4 | Phase 0 commit | `results/phase0_cache_check.json` |
| EXP-000a | 0 | Reproduce `train_mood.py` CV + cross-corpus (historical, leaky) | RAVDESS+CREMA-D, 8882 clips, 4 moods | GroupKFold(6) on speaker, 1 partition | deterministic (GB rs=0) | SVM, GradBoost × plain/graph/both × general/personal | Done, reproduced exactly | best 0.676 macro-F1 (both/personal†/GB) | Phase 0 commit | `results/phase0_train_mood.json`, `logs/phase0_svm.log` (≈7 min) |
| EXP-000b | 0 | Reproduce `tgat.py` CV (historical, leaky) | same | same | 0, 1 | TGAT, SVM, TGAT+SVM × general/personal | Done, reproduced exactly | 0.686 macro-F1 (personal† TGAT+SVM) | Phase 0 commit | `results/phase0_tgat.json`, `logs/phase0_tgat.log` (≈10 min on GPU) |
| — | 0 | Reproduce `tgat.py` cross-corpus and final-model export | | | | | Not re-run (exports models; numbers in `results_tgat.md`) | | | |

Commit hashes: the Phase 0 commit hash is recorded in `RESEARCH_LOG.md` once pushed
(a commit cannot contain its own hash).

Environment: Python 3.12.10, torch 2.11.0+cu128 (CUDA), scikit-learn 1.10.0, numpy 2.5.5, librosa 1.0.1, Windows 11.
