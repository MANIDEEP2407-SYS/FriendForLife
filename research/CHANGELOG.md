# Changelog (research branch `research/leakage-free-ser`)

## Phase 0 — 2026-12-14

- Added `research/` folder with the audit, research log, methodology, results and experiment tracker.
- Added `research/phase0_reproduce.py`: re-runs the original `train_mood.py` / `tgat.py`
  evaluations unchanged (including the known leakage), records extra metrics, and never
  overwrites `models/` or the historical `results*.md`.
- No original source file was modified.

## Phase 1 — 2026-12-14

- **New** `calibration.py`: seeded calibration pools (Protocol A random, Protocol B neutral-only),
  nested k-shot sets, common evaluation set, safe statistics (constant/NaN features, variance
  shrinkage toward a training-speaker prior), metadata export.
- `train_mood.py`: `personalise` renamed `personalise_transductive` (legacy, leaky, kept for
  reproduction only); new `calibrate_split`, `evaluate_calibrated`, `full_metrics`; `main()`
  rewritten on the leak-free protocol with no selection on test folds. It writes
  `research/results/train_mood_leakfree.json` and only rewrites the deployed model with `--export`.
- `tgat.py`: `personalise` → `personalise_transductive`, `cv_tgat` → `cv_tgat_legacy`; new
  `calibrate_split`, `cv_tgat_calibrated`; `main()` rewritten likewise (`--export` opt-in).
- **Bug fix** `tgat._tensors`: the GPU cache was keyed on `id()` of arrays, which Python can reuse
  after an array is freed and which could then serve the previous split's data. It now holds the
  arrays and compares identity. Historical runs were unaffected: Phase 0 reproduced them exactly.
- `tests/`: 35 calibration isolation tests (SVM pipeline + TGAT window pipeline), including
  canary tests showing that the legacy functions fail the same checks.
- `research/phase0_reproduce.py` updated to the legacy function names.
- `requirements.txt`: added `torch` and `pytest`.
- `results.md` / `results_tgat.md` are no longer written by the scripts (historical record).

## Phase 2 — 2026-12-14

- Ran the fixed Phase 2 grid (`research/configs/phase2.json`) with `research/phase2_run.py`.
  Added the result records (`research/results/phase2/*.jsonl`), the generated `summary.md` and
  the run logs.
- `RESULTS.md`: Phase 2 section with the leak-effect comparison, calibration-size curves,
  Protocol B, cross-corpus, TGAT fusion, findings (including negative results) and limitations.
- `.gitignore`: `research/results/phase2/preds/` (per-clip prediction arrays, regenerable).
