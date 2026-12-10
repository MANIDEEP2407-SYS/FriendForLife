# Stage 4 results: voice mood from feature graphs (RAVDESS)

1440 recordings, 24 actors, speaker-independent 6-fold CV (test actors never seen in training).

Feature sets: **plain** = averages/spread of 15 voice features + pause/rate; **graph** = feature-relationship graph (edge weights, centrality, clustering) + temporal graph dynamics; **both** = combined.
**personal** = each speaker compared with their own average voice.

| Task | Features | Baseline | Classifier | Macro-F1 | Accuracy |
|---|---|---|---|---|---|
| 4 moods | plain | general | SVM | 0.546 | 0.598 |
| 4 moods | plain | general | GradBoost | 0.521 | 0.584 |
| 4 moods | plain | personal | SVM | 0.600 | 0.650 |
| 4 moods | plain | personal | GradBoost | 0.606 | 0.665 |
| 4 moods | graph | general | SVM | 0.556 | 0.601 |
| 4 moods | graph | general | GradBoost | 0.544 | 0.599 |
| 4 moods | graph | personal | SVM | 0.595 | 0.636 |
| 4 moods | graph | personal | GradBoost | 0.566 | 0.617 |
| 4 moods | both | general | SVM | 0.606 | 0.660 |
| 4 moods | both | general | GradBoost | 0.580 | 0.641 |
| 4 moods | both | personal | SVM | 0.651 | 0.700 |
| 4 moods | both | personal | GradBoost | 0.629 | 0.686 |
| 8 emotions | plain | general | SVM | 0.474 | 0.481 |
| 8 emotions | plain | general | GradBoost | 0.438 | 0.456 |
| 8 emotions | plain | personal | SVM | 0.549 | 0.552 |
| 8 emotions | plain | personal | GradBoost | 0.548 | 0.560 |
| 8 emotions | graph | general | SVM | 0.479 | 0.485 |
| 8 emotions | graph | general | GradBoost | 0.445 | 0.465 |
| 8 emotions | graph | personal | SVM | 0.527 | 0.533 |
| 8 emotions | graph | personal | GradBoost | 0.502 | 0.513 |
| 8 emotions | both | general | SVM | 0.523 | 0.529 |
| 8 emotions | both | general | GradBoost | 0.489 | 0.508 |
| 8 emotions | both | personal | SVM | 0.611 | 0.618 |
| 8 emotions | both | personal | GradBoost | 0.582 | 0.594 |

Chance level: 4 moods ≈ 0.25 accuracy, 8 emotions ≈ 0.125.

**Saved model:** both features, SVM, best on 4 moods with personal baseline (macro-F1 0.651).

Confusion matrix for that model (rows = true, cols = predicted):

| |calm|happy/excited|sad/down|stressed/upset|
|---|---|---|---|---|
| calm |219|17|38|14|
| happy/excited |14|254|17|99|
| sad/down |45|18|67|62|
| stressed/upset |13|64|31|468|

Caveats: RAVDESS is acted, exaggerated emotion recorded in a studio by 24 North American actors; real everyday speech will score lower. 'Personal' normalisation here uses each actor's whole set of clips, the stand-in for a user's running baseline. RAVDESS is licensed CC BY-NC-SA 4.0 (non-commercial).
