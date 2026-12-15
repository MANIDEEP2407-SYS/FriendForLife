# Methodology

Living document. Every protocol change is recorded here with the commit that introduced it.

## Research question

Can voice-feature relationship graphs, combined with a small amount of personal speaker
calibration, generalise across languages better than conventional acoustic features and
self-supervised speech representations?

## Historical protocol (pre-Phase 1, commit `9691d77`) — superseded, kept for the record

- Data: RAVDESS speech (24 speakers, 1440 clips) + CREMA-D (91 speakers, 7442 clips), 4 "moods"
  (see `PHASE0_AUDIT.md` §2 for the mapping).
- Split: `GroupKFold(n_splits=6)` on speaker id, one partition, no shuffle.
- "Personal" normalisation: per-speaker z-score with statistics from **all** of that speaker's
  clips, including test clips (transductive; leakage L1).
- Selection: best configuration selected on the reported folds (L2).
- Metrics: macro-F1, accuracy.

This protocol is **not** valid for the research claims. Its numbers are reported only as
historical baselines in `RESULTS.md`.

## Terminology to be used from Phase 1 on

- **Speaker-independent (zero-shot speaker)**: no clip of a test speaker is used for training,
  normalisation, calibration, selection or tuning.
- **k-shot speaker calibration**: k clips of each test speaker are used (features only, no
  labels under Protocol A) to compute normalisation statistics; those k clips are removed from
  the evaluation set. Results under calibration are *not* zero-shot speaker results.
- **Protocol A**: calibration clips chosen without labels (seeded random).
- **Protocol B**: neutral-only calibration clips (assumes the user can provide neutral speech
  at enrolment). Never mixed with Protocol A in one reported number.
- **Speaker-independent, text-dependent**: both corpora reuse a fixed sentence set across speakers.

## Leakage-free k-shot calibration (Phase 1, from the Phase 1 commit on)

Implemented in `calibration.py`, used by `train_mood.calibrate_split` / `evaluate_calibrated`
and `tgat.calibrate_split` / `cv_tgat_calibrated`.

1. **Calibration pool.** For every speaker a pool is drawn once per calibration seed:
   Protocol A = 20 clips chosen at random (seeded with `[seed, speaker id]`, no labels);
   Protocol B = all of the speaker's neutral clips (original corpus label RAVDESS `01`,
   CREMA-D `NEU`; RAVDESS "calm" is **not** neutral), in seeded random order.
2. **k-shot.** k-shot calibration uses the first k pool clips, so the k = 2 set is a subset of the
   k = 5 set, and so on. k ∈ {0, 2, 5, 10, 20} (A); k ∈ {0, 2, 4} pooled, plus k = 10 on CREMA-D
   only (B). Larger Protocol B k values are infeasible and are not reported.
3. **Common evaluation set.** All pool clips are removed from evaluation for every k, k = 0
   included, so all k values are scored on identical clips. Protocol A: 8882 − 115 × 20 = 6582
   clips. Protocol B: 7699 clips (no neutral clip is evaluated, so "calm" is represented only by
   RAVDESS calm). Results from A and B are never pooled or compared as one number.
4. **Test speakers** are normalised with statistics from their k calibration clips only
   (utterance vectors for SVM/GradBoost; the valid 0.5 s window vectors for TGAT). Speakers whose
   pool is smaller than k are excluded from that evaluation, and the exclusion is recorded in the metadata.
5. **Training speakers (matched k-shot).** Each training speaker is normalised with k clips
   drawn at random from its own clips (Protocol B: from its neutral clips), with a separate
   seeded draw. All training-speaker clips are still used for training.
6. **Variance shrinkage** (fixed a priori, n0 = 5): var = (k·s² + 5·prior) / (k + 5), where the
   prior is the mean within-speaker variance of the **training speakers** of that split.
   Constant features get std 1 (centring only), and NaNs are ignored. Phase 5 ablates n0.
7. **k = 0** is the original non-personalised setting (StandardScaler / train-fold window
   statistics fitted on training clips only).
8. Labels are used only to train on training folds. Tests in `tests/` check that evaluation
   features and labels cannot change calibration statistics or predictions.

Reporting language: results with k > 0 are "speaker-independent training with k-shot
target-speaker calibration", not zero-shot speaker-independent results.

Fixed a priori (not tuned on test folds): pool size 20, n0 = 5, live/export calibration k = 15
(matches the bot's 15-utterance baseline threshold), and the deployed configuration (both / GradBoost).

## Phase 3 — Frozen WavLM baseline

Owner decisions (2026-12-14): evaluate both WavLM Base+ and WavLM Large; keep the encoder
frozen and train a small head; combine layers with learned weights instead of picking a layer.

- **Encoders:** `microsoft/wavlm-base-plus` (revision `4c66d48…`, 13 hidden states × 768) and
  `microsoft/wavlm-large` (revision `c1423ed…`, 25 hidden states × 1024), pinned in
  `research/configs/phase3.json`. Each encoder's own feature extractor is used (Base+: no
  waveform normalisation; Large: per-utterance zero-mean/unit-variance, as published).
  Audio is loaded at 16 kHz mono with librosa, exactly like the classical features, in the same
  clip order (checked against `features_all.npz`).
- **Pooling:** for every hidden state (including the CNN/embedding output), mean and std over
  frames → an (L, 2H) utterance matrix. It is cached once in float16 in `data/wavlm_<tag>.npz`
  (git-ignored) and contains no label information.
- **Calibration:** the Phase 1 protocol, unchanged, applied per dimension to the flattened
  (L·2H) vector: k-shot per-speaker z-score, matched k-shot draws for training speakers,
  n0 = 5 variance shrinkage toward the training-speaker prior, NaN for infeasible test speakers.
  At k = 0 the head receives a global z-score fitted on the training clips of the split. The
  calibration plans, seeds and common evaluation sets are identical to Phase 2, and the runner
  asserts that every run scores exactly the same clips as the matching Phase 2 run (paired design).
- **Head:** softmax-weighted sum over all L layers (weights learned per fold, initialised
  uniform) → Dropout 0.2 → Linear(2H, 256) → ReLU → Dropout 0.2 → Linear(256, 4). AdamW
  (lr 1e-3, wd 1e-2), batch 128, 30 epochs with a cosine schedule, balanced class weights,
  label smoothing 0.05. The epoch is chosen by macro-F1 on about 10% of the training speakers
  (the same rule as `tgat.py`). Model seeds 0 and 1 have their probabilities averaged. These
  values were fixed before any Phase 3 result and are not tuned on test folds.
- **Reported:** the same grid as Phase 2 (Protocol A k ∈ {0, 2, 5, 10, 20}, B k ∈ {0, 2, 4},
  B CREMA-D only k ∈ {0, 10}, cross-corpus k ∈ {0, 2, 5, 10, 20}), plus paired differences
  against Phase 2 SVM (`both`) and TGAT+SVM on identical clips, and the learned layer weights.
- **Not done here:** fine-tuning WavLM, and fusing WavLM with the graph features (Phase 4).

## Phase 7 — Cross-language evaluation

Fixed in `research/configs/phase7.json` (commit `1149f13`) before any run.

- **Targets:** Leave-One-Language-Out: English (RAVDESS + CREMA-D), French (CaFE), Bangla (SUBESCO),
  Italian (Emozionalmente). The last three are also Leave-One-Corpus-Out. Two further LOCO targets,
  RAVDESS and CREMA-D, keep the other English corpus in training.
- **Terms:** zero-shot language transfer (LOLO, k = 0); few-shot speaker calibration (k > 0 unlabelled
  clips set the target speaker's mean and variance, no weight is updated); speaker-independent transfer
  (same-language GroupKFold reference); supervised target-language adaptation is not performed.
- **Systems:** RBF-SVM (C = 10) on plain, graph, plain + graph and eGeMAPSv02; TGAT; frozen WavLM
  Base+/Large with a linear or MLP head; WavLM-L with early graph fusion; the unweighted average of
  WavLM-L and TGAT. Hyperparameters are those of Phases 2–4.
- **Calibration:** Protocol A, n0 = 5, m0 = 5 (main) and m0 = 0 (sensitivity: SVMs and WavLM-L MLP).
  Training speakers get matched k-shot draws; shrinkage priors come from the source languages only.
  All k of a target share the same scored clips.
- **Statistics:** macro-F1 averaged over the 4 languages and 3 calibration seeds; speaker bootstrap
  within corpus (2000), paired speaker permutation (5000), Holm over 11 tests. Per-target intervals are
  secondary and uncorrected.
- **Stability analysis** (descriptive, uses labels of all corpora, informs no model): Pearson r between
  corpora of speaker-centred mood-vs-rest effect vectors, with split-half r as the reliability reference.

## Phase 9 — Streaming simulation

Configuration: `research/configs/phase9.json`. Speaker-grouped six-fold cross-validation on RAVDESS + CREMA-D with
the deployed configuration retrained per fold. Test clips arrive in random order (3 orders), and each is normalised
with earlier clips of the same speaker only. Speaker bootstrap (2000) and paired permutation (5000), seed 2029.
