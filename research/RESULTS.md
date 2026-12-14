# Results

> Phase 1 smoke run (EXP-001, single calibration seed, **not a reported result**): with the
> leak-free protocol on the common evaluation set, the SVM on `both` gets macro-F1 0.595 (k = 0),
> 0.534 (k = 2) and 0.648 (k = 20) under Protocol A, and 0.538 / 0.518 / 0.525 (k = 0 / 2 / 4)
> under Protocol B. Phase 2 replaces this with the full multi-seed evaluation.

All numbers are produced by code in this repository; raw outputs are in `research/results/`.
Nothing here is copied from earlier reports without being re-run.

## Historical reproduction (Phase 0, EXP-000) — CONTAINS LEAKAGE, NOT VALID FOR CLAIMS

Protocol: original code at `9691d77`, run unchanged through `research/phase0_reproduce.py`.
RAVDESS + CREMA-D, 8882 clips, 115 speakers, 4 moods (chance ≈ 0.25), `GroupKFold(6)` on speaker,
single partition. **"personal" rows use test-speaker statistics from all of that speaker's clips
(leakage L1) and the best rows were selected on the reported folds (L2).**

Outcome: every macro-F1 and accuracy value in the historical `results.md` and `results_tgat.md`
was reproduced to 3 decimals (14/14 SVM/GradBoost rows, 6/6 TGAT rows). The TGAT run is
deterministic on this machine (CUDA, seeds 0 and 1).

### EXP-000a: `train_mood.py` CV

| Features | Baseline | Classifier | Macro-F1 | Weighted-F1 | UAR | Accuracy | F1 RAVDESS | F1 CREMA-D |
|---|---|---|---|---|---|---|---|---|
| plain | general | SVM | 0.565 | 0.588 | 0.604 | 0.581 | 0.547 | 0.562 |
| plain | general | GradBoost | 0.562 | 0.602 | 0.568 | 0.600 | 0.521 | 0.561 |
| plain | personal† | SVM | 0.633 | 0.658 | 0.665 | 0.652 | 0.552 | 0.642 |
| plain | personal† | GradBoost | 0.632 | 0.664 | 0.639 | 0.663 | 0.547 | 0.639 |
| graph | general | SVM | 0.558 | 0.602 | 0.561 | 0.601 | 0.520 | 0.558 |
| graph | general | GradBoost | 0.561 | 0.608 | 0.553 | 0.613 | 0.517 | 0.558 |
| graph | personal† | SVM | 0.614 | 0.655 | 0.612 | 0.656 | 0.564 | 0.618 |
| graph | personal† | GradBoost | 0.614 | 0.655 | 0.605 | 0.659 | 0.560 | 0.616 |
| both | general | SVM | 0.601 | 0.641 | 0.604 | 0.641 | 0.555 | 0.602 |
| both | general | GradBoost | 0.610 | 0.650 | 0.606 | 0.652 | 0.563 | 0.608 |
| both | personal† | SVM | 0.669 | 0.702 | 0.667 | 0.703 | 0.616 | 0.674 |
| both | personal† | GradBoost | 0.676 | 0.707 | 0.675 | 0.708 | 0.612 | 0.679 |

Cross-corpus (config selected on the pooled CV above, personal† on the target corpus):

| Train | Test | Config | Macro-F1 | UAR | Accuracy |
|---|---|---|---|---|---|
| RAVDESS | CREMA-D | both / personal† / GradBoost | 0.370 | 0.373 | 0.473 |
| CREMA-D | RAVDESS | both / personal† / GradBoost | 0.368 | 0.376 | 0.478 |

### EXP-000b: `tgat.py` CV (2 seeds averaged; SVM on `both`)

| Baseline | Model | Macro-F1 | Weighted-F1 | UAR | Accuracy | F1 RAVDESS | F1 CREMA-D | Recall calm / happy / sad / stressed |
|---|---|---|---|---|---|---|---|---|
| general | SVM | 0.601 | 0.642 | 0.602 | 0.642 | 0.557 | 0.602 | 0.599 / 0.534 / 0.544 / 0.729 |
| general | TGAT | 0.564 | 0.591 | 0.592 | 0.584 | 0.495 | 0.568 | 0.640 / 0.559 / 0.599 / 0.572 |
| general | TGAT+SVM | 0.618 | 0.650 | 0.631 | 0.647 | 0.562 | 0.620 | 0.673 / 0.563 / 0.602 / 0.687 |
| personal† | SVM | 0.669 | 0.702 | 0.665 | 0.703 | 0.613 | 0.675 | 0.650 / 0.609 / 0.618 / 0.785 |
| personal† | TGAT | 0.635 | 0.656 | 0.665 | 0.652 | 0.560 | 0.642 | 0.738 / 0.616 / 0.677 / 0.630 |
| personal† | TGAT+SVM | 0.686 | 0.712 | 0.697 | 0.711 | 0.618 | 0.690 | 0.744 / 0.638 / 0.664 / 0.743 |

Confusion, personal† TGAT+SVM (rows true, cols predicted; calm, happy, sad, stressed):
`[[1023, 75, 147, 130], [109, 1055, 33, 458], [203, 43, 972, 245], [260, 400, 467, 3262]]`

† transductive per-speaker normalisation using all test-speaker clips (leakage L1).

Notes: the SVM accuracy differs by 0.001 between the two tables because `tgat.py` takes
argmax of softmaxed one-vs-rest decision scores, while `train_mood.py` uses `predict`.

### Observations (historical, leakage-affected; to be re-tested in Phase 2)

- The personal-vs-general gap is +0.06 to +0.07 macro-F1 for every feature set. Phase 1 must
  find out how much of this gap survives once the leak is removed.
- Without personalisation, `graph` alone is not better than `plain` (0.558 vs 0.565 SVM); only
  `both` improves (0.601). TGAT alone is below the SVM in both settings; the gain comes from fusion.
- Cross-corpus performance (≈0.37) is far below within-corpus CV (≈0.6–0.68).
- Single partition, no variance estimates for SVM/GradBoost.
