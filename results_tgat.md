# Temporal GAT results (RAVDESS + CREMA-D)

8882 clips, 115 speakers, 4 moods (chance ≈ 0.25). Same speaker-independent 6-fold splits as results.md. Early stopping uses ~10% of the *training* speakers, never test speakers. 2 seeds averaged.

## Speaker-independent CV

| Baseline | Model | Macro-F1 | Accuracy | F1 RAVDESS | F1 CREMA-D |
|---|---|---|---|---|---|
| general | SVM (previous best) | 0.601 | 0.642 | 0.557 | 0.602 |
| general | Temporal GAT | 0.564 | 0.584 | 0.495 | 0.568 |
| general | Temporal GAT + SVM | 0.618 | 0.647 | 0.562 | 0.620 |
| personal | SVM (previous best) | 0.669 | 0.703 | 0.613 | 0.675 |
| personal | Temporal GAT | 0.635 | 0.652 | 0.560 | 0.642 |
| personal | Temporal GAT + SVM | 0.686 | 0.711 | 0.618 | 0.690 |

## Cross-dataset (personal baseline)

| Train -> Test | Model | Macro-F1 | Accuracy |
|---|---|---|---|
| RAVDESS -> CREMA-D | SVM | 0.347 | 0.463 |
| RAVDESS -> CREMA-D | Temporal GAT | 0.314 | 0.383 |
| RAVDESS -> CREMA-D | Temporal GAT + SVM | 0.341 | 0.454 |
| CREMA-D -> RAVDESS | SVM | 0.383 | 0.474 |
| CREMA-D -> RAVDESS | Temporal GAT | 0.366 | 0.419 |
| CREMA-D -> RAVDESS | Temporal GAT + SVM | 0.388 | 0.465 |

**Model:** 15 voice-feature nodes per 0.5 s window, 5 statistics per node; 2 multi-head GAT layers with a learned correlation edge bias; attention readout over nodes; bidirectional GRU over windows; attention pooling over time.
