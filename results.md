# Voice mood results: RAVDESS + CREMA-D

8882 clips from 115 speakers (RAVDESS 1440, CREMA-D 7442). Task: 4 moods (calm, happy/excited, sad/down, stressed/upset). Chance ≈ 0.25.

Feature sets: **plain** = averages/spread of 15 voice features + pause/rate; **graph** = feature-relationship graph (edge weights, centrality, clustering) + temporal graph dynamics; **both** = combined. **personal** = each speaker compared with their own average voice.

## Speaker-independent 6-fold CV (test speakers never seen in training)

| Features | Baseline | Classifier | Macro-F1 | Accuracy | F1 on RAVDESS | F1 on CREMA-D |
|---|---|---|---|---|---|---|
| plain | general | SVM | 0.565 | 0.581 | 0.547 | 0.562 |
| plain | general | GradBoost | 0.562 | 0.600 | 0.521 | 0.561 |
| plain | personal | SVM | 0.633 | 0.652 | 0.552 | 0.642 |
| plain | personal | GradBoost | 0.632 | 0.663 | 0.547 | 0.639 |
| graph | general | SVM | 0.558 | 0.601 | 0.520 | 0.558 |
| graph | general | GradBoost | 0.561 | 0.613 | 0.517 | 0.558 |
| graph | personal | SVM | 0.614 | 0.656 | 0.564 | 0.618 |
| graph | personal | GradBoost | 0.614 | 0.659 | 0.560 | 0.616 |
| both | general | SVM | 0.601 | 0.641 | 0.555 | 0.602 |
| both | general | GradBoost | 0.610 | 0.652 | 0.563 | 0.608 |
| both | personal | SVM | 0.669 | 0.703 | 0.616 | 0.674 |
| both | personal | GradBoost | 0.676 | 0.708 | 0.612 | 0.679 |

## Cross-dataset (both, personal, GradBoost)

Trained on one dataset only, tested on the other: closest to how it will behave on a new person's real voice.

| Train | Test | Macro-F1 | Accuracy |
|---|---|---|---|
| RAVDESS | CREMA-D | 0.370 | 0.473 |
| CREMA-D | RAVDESS | 0.368 | 0.478 |

**Saved model:** both features, GradBoost, personal baseline (macro-F1 0.676).

Confusion matrix (rows = true, cols = predicted):

| |calm|happy/excited|sad/down|stressed/upset|
|---|---|---|---|---|
| calm |927|66|160|222|
| happy/excited |92|1012|23|528|
| sad/down |201|46|931|285|
| stressed/upset |231|370|373|3415|

Caveats: both datasets are acted emotion; real everyday speech will score lower. 'Personal' uses each speaker's whole set of clips as the stand-in for a user's running baseline.

Licences: RAVDESS CC BY-NC-SA 4.0 (non-commercial); CREMA-D Open Database License (ODbL). The saved model is trained on both, so the non-commercial RAVDESS terms apply to it.
