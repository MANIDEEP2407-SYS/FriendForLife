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
