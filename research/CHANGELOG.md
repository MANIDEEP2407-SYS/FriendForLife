# Changelog (research branch `research/leakage-free-ser`)

## Phase 0 — 2026-12-14

- Added `research/` folder with the audit, research log, methodology, results and experiment tracker.
- Added `research/phase0_reproduce.py`: re-runs the original `train_mood.py` / `tgat.py`
  evaluations unchanged (including the known leakage), records extra metrics, and never
  overwrites `models/` or the historical `results*.md`.
- No original source file was modified.
