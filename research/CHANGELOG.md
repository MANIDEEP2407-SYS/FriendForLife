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

## Phase 3 — 2026-12-15

- **New** `wavlm_ser.py`: frozen WavLM embedding extraction (pinned Base+/Large revisions,
  per-layer mean+std pooling, cached in git-ignored `data/`), leak-free calibration on embeddings,
  layer-weighted MLP head with speaker-held-out early stopping, and k-shot CV.
- **New** `tests/test_wavlm_calibration.py` (11 tests): equivalence with the classical
  calibration, independence from evaluation clips and labels, k = 0 fitted on training clips only,
  NaN for infeasible speakers, pooling, and layer weights.
- **New** `research/configs/phase3.json`, `research/phase3_run.py` (paired with Phase 2,
  with an assertion that the scored clips are identical), `research/phase3_controls.py`
  (label-shuffle control).
- Results in `research/results/phase3/`; `RESULTS.md`, `METHODOLOGY.md` and the tracker updated.

## Phase 4 — 2026-12-15

- `wavlm_ser.py`: optional early-fusion input (extra per-clip features after layer weighting).
  `research/phase4_run.py`: late and early fusion grids, paired with Phase 3. 4 new tests.
- Results in `research/results/phase4/`. A negative result is recorded in `RESULTS.md`.

## Phase 5 — 2026-12-15

- Opt-in ablation switches: mean shrinkage (`calibration.fit_stats` / `normalise`,
  `train_mood.calibrate_split`, `wavlm_ser.calibrate_split`, `mean_shrink`, default 0) and WavLM
  layer mode (`HEAD["layer_mode"]`: learned, uniform or last; default learned). Defaults unchanged.
- `wavlm_ser.extract(out=...)` for the Phase 6 caches. A variable-shadowing bug in the new
  save path was fixed before any result used it.
- New `research/phase5_stats.py` (cluster bootstrap and permutation tests, Holm),
  `research/phase5_ablate.py`, `tests/test_phase5_ablations.py`.

## Phase 6 — 2026-12-15

- **New** `multilingual.py` (CaFE, SUBESCO, Emozionalmente loaders with the RAVDESS mood mapping;
  feature and WavLM caches in git-ignored `data/multilingual/`), `tests/test_multilingual.py`,
  `research/phase6_run.py`, `research/configs/phase6.json`, `research/PHASE6_DATA.md`.
- Results in `research/results/phase6/`.

## Corrections — 2026-12-15

- `RESULTS.md`: ranges quoted in the findings text were recomputed from the result records. Phase 3
  Δ ranges are now given per protocol (the old text applied the Protocol A range to all protocols);
  Phase 4 cross-corpus late fusion is −0.042 to −0.088 (was −0.066), and late fusion is worse in
  179 of 180 cells (was "every cell"); Phase 6 WavLM vs SVM is +0.17 to +0.29 (was +0.19).
  The commit messages of `8e0c2c6` and `733eab0` still carry the old wording. No result, table or
  conclusion changed.

## Phase 7 — 2026-12-16

- **New** `crosslingual.py`, `research/phase7_run.py`, `research/phase7_stats.py`,
  `research/configs/phase7.json`, `tests/test_phase7.py` (13 tests); opt-in options in `wavlm_ser.py`
  and `tgat.py` (defaults unchanged); `opensmile` in `requirements.txt`.
- **Fix** (`f64d048`): parallel SVM jobs could not be unpickled in workers; nothing had been saved.
- Results in `research/results/phase7/`, logs in `research/logs/phase7_*.log`.
- **Correction, Phase 6:** the Emozionalmente k-grid is scored on 166 speakers, not 181. 181 speakers are
  feasible, but 15 have exactly 10 clips and contribute no scored clip. `results/phase6/summary.md`
  and its records still show the feasible count. Scored clips, scores and statistics are unchanged.
- **Qualification, Phase 6:** "never hurts significantly" for m0 = 5 holds for same-language training only.

## Phases 8 and 9 — 2026-12-16

- **New** `research/PHASE8_ACCESS.md` (access check and the protocol to use later; no experiment run).
- **New** `research/phase9_sim.py`, `research/phase9_bot.py`, `research/PHASE9_CHATBOT.md`, `tests/test_friend_bot.py`
  (53 tests), results in `research/results/phase9/`.
- `friend_bot.py`: private text leaves the context when private mode changes; unreadable memory is kept; atomic
  saves; microphone errors do not end the chat; search queries are cleaned; fixed safety message for distress;
  the prompt asks for one language and no diagnosis.
- `.gitignore`: `memory.bin.*`.
- `README.md`: the score table used the old, leaky evaluation; replaced with leakage-controlled numbers.
- `RESULTS.md`: the Phase 2 "inflation" is now described as an upper bound on the leak, because the old procedure
  also used more clips. Phase 5/6 advice to change the bot's baseline is withdrawn.

## Phase 10 — 2026-12-16

- **New** `paper/`: manuscript draft, figures with their script, and notes on candidate journals.
