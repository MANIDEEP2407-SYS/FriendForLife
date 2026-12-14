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
