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

---

## Phase 2 — Leak-free results (EXP-002)

Full tables: `research/results/phase2/summary.md` (generated from the `*.jsonl` records by
`python research/phase2_run.py --part summary`). Config: `research/configs/phase2.json`.

Protocol: GroupKFold(6) on speaker (same single partition as the historical runs), k-shot
calibration from `calibration.py` (pool 20 clips per speaker, variance shrinkage n0 = 5),
common evaluation set per protocol (A: 6582 clips, B: 7699 clips, B CREMA-D only: 6355 clips).
Mean ± SD over calibration seeds 0, 1, 2. **The SD measures only calibration-draw variability on
the same speakers and the same fold partition; it is not a between-sample confidence interval.**
Significance testing is Phase 5. No configuration was selected using these numbers.

### Main table, Protocol A (macro-F1, same 6582 clips in every cell)

| Model | k = 0 | k = 2 | k = 5 | k = 10 | k = 20 | Leaky personal† (same clips) |
|---|---|---|---|---|---|---|
| SVM, plain | 0.565 ± 0.004 | 0.497 ± 0.003 | 0.552 ± 0.012 | 0.586 ± 0.005 | 0.609 ± 0.006 | 0.635 ± 0.002 |
| SVM, graph | 0.560 ± 0.002 | 0.494 ± 0.004 | 0.543 ± 0.007 | 0.574 ± 0.002 | 0.592 ± 0.005 | 0.615 ± 0.002 |
| SVM, both | 0.600 ± 0.004 | 0.532 ± 0.002 | 0.587 ± 0.003 | 0.617 ± 0.003 | 0.644 ± 0.005 | 0.669 ± 0.002 |
| GradBoost, both | 0.608 ± 0.006 | 0.527 ± 0.014 | 0.589 ± 0.008 | 0.623 ± 0.007 | 0.647 ± 0.008 | 0.677 ± 0.003 |
| TGAT | 0.564 ± 0.005 | 0.531 ± 0.007 | 0.573 ± 0.007 | 0.597 ± 0.011 | 0.613 ± 0.004 | — |
| TGAT+SVM | 0.617 ± 0.004 | 0.566 ± 0.002 | 0.614 ± 0.003 | 0.646 ± 0.003 | **0.672 ± 0.006** | — |

† historical transductive `personalise()` (uses all of a test speaker's clips), run on the same
evaluation clips for reference only. TGAT models: 2 model seeds averaged per calibration seed,
40 epochs, early-stopping epoch chosen on held-out training speakers.

Other metrics for TGAT+SVM, Protocol A, k = 20: UAR 0.682 ± 0.006, weighted-F1 0.702 ± 0.005,
accuracy 0.700 ± 0.005, F1 RAVDESS 0.600 ± 0.015, F1 CREMA-D 0.677 ± 0.005.

### Protocol B (neutral-only calibration), macro-F1

| Model | k = 0 | k = 2 | k = 4 | CREMA-D only k = 0 | CREMA-D only k = 10 |
|---|---|---|---|---|---|
| SVM, both | 0.538 | 0.514 ± 0.006 | 0.526 ± 0.001 | 0.478 | 0.504 ± 0.001 |
| GradBoost, both | 0.557 | 0.535 ± 0.000 | 0.553 ± 0.005 | 0.484 | 0.499 ± 0.003 |
| TGAT+SVM | 0.550 | 0.550 ± 0.001 | 0.557 ± 0.005 | 0.483 | 0.508 ± 0.002 |

Protocol B numbers are not comparable with Protocol A: the evaluation sets differ (neutral clips
are removed from evaluation in B, which changes the class mix towards "stressed").

### Cross-corpus (train one corpus, test the other; Protocol A calibration on the target)

| Train → test | Classifier | k = 0 | k = 2 | k = 5 | k = 10 | k = 20 |
|---|---|---|---|---|---|---|
| CREMA-D → RAVDESS | SVM | 0.219 ± 0.006 | 0.292 ± 0.012 | 0.325 ± 0.016 | 0.362 ± 0.016 | 0.379 ± 0.028 |
| CREMA-D → RAVDESS | GradBoost | 0.183 ± 0.005 | 0.280 ± 0.005 | 0.329 ± 0.029 | 0.357 ± 0.012 | 0.360 ± 0.011 |
| RAVDESS → CREMA-D | SVM | 0.282 ± 0.001 | 0.299 ± 0.014 | 0.337 ± 0.022 | 0.345 ± 0.004 | 0.348 ± 0.004 |
| RAVDESS → CREMA-D | GradBoost | 0.300 ± 0.003 | 0.329 ± 0.006 | 0.355 ± 0.012 | 0.364 ± 0.008 | 0.358 ± 0.012 |

### Findings

1. **The leak inflated personalised results.** On identical clips, the historical transductive
   normalisation scores 0.669 (SVM, both) and 0.677 (GradBoost, both). Honest k = 20 calibration
   scores 0.644 and 0.647: an inflation of about 0.025–0.03 macro-F1 even against the
   best leak-free setting, and about 0.07 against the uncalibrated model.
   *Note added 2026-12-16:* the historical procedure also uses more clips per speaker (60–82 instead
   of 20), so the 0.025–0.03 gap mixes leakage with more calibration data. It is an upper bound on
   the leak itself.
2. **Personalisation still helps, but needs enough clips.** With 20 label-independent clips
   per speaker, macro-F1 improves by +0.044 (SVM, both), +0.039 (GradBoost, both) and +0.055
   (TGAT+SVM) over k = 0.
3. **Negative result: k = 2 hurts in every model (−0.03 to −0.08), and k = 5 does not beat
   k = 0 for the classical models.** A speaker mean estimated from 2–5 random clips with mixed
   emotions is noisy and partly carries the emotion of those clips. Shrinkage (n0 = 5) is
   applied only to the variance, not the mean. Whether the mean should also be shrunk is a
   Phase 5 ablation, not something to tune here.
4. **Negative result: neutral-only calibration (Protocol B) at feasible k (2, 4) does not
   help** for SVM or GradBoost. It is roughly neutral for TGAT+SVM. Among CREMA-D speakers with
   10 neutral clips it gives +0.015 to +0.026.
5. **The best leak-free model is TGAT+SVM fusion at k = 20 (0.672 ± 0.006)**, which is
   +0.028 over SVM on `both` at the same k. Without calibration, fusion scores 0.617 vs 0.600.
   TGAT alone is below the SVM at every k.
6. **Graph features alone do not beat plain features** (0.592 vs 0.609 at k = 20; 0.560 vs
   0.565 at k = 0). Only the combination `both` helps (+0.035 over plain). This matches the
   historical observation.
7. **Cross-corpus generalisation is poor** (0.18–0.30 macro-F1 at k = 0, at most 0.38 at
   k = 20), against about 0.60–0.67 within-corpus. Target-speaker calibration gives the largest
   relative gain here (up to +0.16).
8. RAVDESS F1 is consistently below CREMA-D F1 (e.g. 0.600 vs 0.677 for fusion at k = 20).
   The "stressed" class (anger, fear, disgust) dominates and absorbs many "happy" errors. See
   the confusion matrices in `summary.md`.

### Limitations of these numbers

- Single fold partition. The calibration-seed SD understates real uncertainty. Speaker-level
  bootstrap or paired tests are scheduled for Phase 5.
- Acted corpora only (RAVDESS, CREMA-D), English only.
- Hyperparameters are the historical defaults (SVM C = 10, GradBoost defaults, TGAT as in
  `tgat.py`). None were tuned in Phase 2.
- The SVM inside the TGAT part predicts with argmax of softmaxed one-vs-rest scores, so its
  numbers differ from the classical part by ≤ 0.003.

---

## Phase 3 — Frozen WavLM baseline (EXP-003)

Full tables: `research/results/phase3/summary.md`. Protocol: `METHODOLOGY.md` §Phase 3.
Config: `research/configs/phase3.json`, fixed before any Phase 3 result. Every run scores
**exactly the same clips** as the matching Phase 2 run, which the runner asserts, so
differences are paired. Mean ± SD over calibration seeds 0, 1, 2. The SD covers the
calibration draw only.

### Protocol A (macro-F1, 6582 clips)

| Model | k = 0 | k = 2 | k = 5 | k = 10 | k = 20 |
|---|---|---|---|---|---|
| SVM, both (Phase 2) | 0.600 ± 0.004 | 0.532 ± 0.002 | 0.587 ± 0.003 | 0.617 ± 0.003 | 0.644 ± 0.005 |
| TGAT+SVM (Phase 2) | 0.617 ± 0.004 | 0.566 ± 0.002 | 0.614 ± 0.003 | 0.646 ± 0.003 | 0.672 ± 0.006 |
| WavLM Base+ (frozen) | 0.772 ± 0.003 | 0.711 ± 0.003 | 0.781 ± 0.007 | 0.812 ± 0.002 | 0.830 ± 0.004 |
| WavLM Large (frozen) | 0.800 ± 0.002 | 0.729 ± 0.014 | 0.792 ± 0.002 | 0.830 ± 0.002 | **0.849 ± 0.004** |

WavLM Large, k = 20: UAR 0.867, weighted-F1 0.861, accuracy 0.859, F1 RAVDESS 0.855,
F1 CREMA-D 0.847. Paired Δ macro-F1 against TGAT+SVM on the same clips and calibration draws:
Base+ +0.144 to +0.167, Large +0.162 to +0.184, at every k.

### Protocol B and cross-corpus (macro-F1)

| Setting | SVM, both | TGAT+SVM | WavLM Base+ | WavLM Large |
|---|---|---|---|---|
| B, k = 0 | 0.538 | 0.550 | 0.686 | 0.715 |
| B, k = 4 | 0.526 | 0.557 | 0.690 ± 0.005 | 0.722 ± 0.005 |
| B CREMA-D only, k = 0 → 10 | 0.478 → 0.504 | 0.483 → 0.508 | 0.579 → 0.601 | 0.597 → 0.615 |
| CREMA-D → RAVDESS, k = 0 | 0.219 | — | 0.392 | 0.391 |
| CREMA-D → RAVDESS, k = 20 | 0.379 | — | 0.627 ± 0.006 | 0.643 ± 0.015 |
| RAVDESS → CREMA-D, k = 0 | 0.282 | — | 0.412 | 0.398 |
| RAVDESS → CREMA-D, k = 20 | 0.348 | — | 0.489 ± 0.010 | 0.547 ± 0.014 |

### Sanity control

Label-shuffle control (`research/phase3_controls.py`, `results/phase3/controls.jsonl`): WavLM
Base+ trained on permuted training labels and scored on the true labels gives macro-F1 0.231
(k = 0) and 0.248 (k = 20), which is chance level. The pipeline has no path from evaluation
labels to predictions. This matches the unit tests in `tests/test_wavlm_calibration.py`.

### Findings

1. **Frozen WavLM beats the hand-crafted graph pipeline by a wide margin** at every k and in
   every protocol (mean paired Δ per setting): over SVM on `both`, +0.17 to +0.21 (Protocol A),
   +0.15 to +0.20 (B) and +0.10 to +0.12 (B, CREMA-D only); over TGAT+SVM, +0.14 to +0.18,
   +0.11 to +0.17 and +0.09 to +0.11.
2. **Large beats Base+** by +0.02 to +0.03 within corpus, and by up to +0.06 for
   RAVDESS → CREMA-D at k = 20.
3. **k-shot calibration still helps WavLM** at k ≥ 10: Large +0.049 at k = 20.
   **The k = 2 dip persists** (−0.06 to −0.07), so it comes from the calibration protocol (a
   noisy mean from 2 clips), not from the hand-crafted features. Phase 5 ablates mean shrinkage.
4. **Cross-corpus transfer improves the most**: CREMA-D → RAVDESS at k = 20 is 0.643 vs 0.379.
   Target-speaker calibration contributes +0.25 here, much more than within corpus.
5. **The learned layer weights favour the middle layers** (Base+ layers 4–7, Large layers 9–12),
   and the top layers get the least weight. This matches published layer analyses of
   self-supervised speech models for paralinguistic tasks. These weights are descriptive and
   were not used to select anything.
6. The "stressed" class (the largest) is still the main source of errors, mostly confused with
   "sad" (see the confusion matrices in `summary.md`).

### Limitations

- WavLM was pre-trained on large English corpora, and how much they overlap with RAVDESS or
  CREMA-D is not documented. The acted corpora are public, so some pre-training exposure cannot
  be ruled out. This affects absolute numbers more than the protocol comparisons.
- The head hyperparameters are a priori defaults and were not tuned. No fine-tuning was done.
- Single fold partition; no significance tests yet (Phase 5).

---

## Phase 4 — WavLM + graph fusion (EXP-004)

Full tables: `research/results/phase4/summary.md`. Config (fixed before the run):
`research/configs/phase4.json`. Every system is scored on the same clips as Phase 3 WavLM, and
Δ is paired (same checkpoint, same calibration draw).

| Protocol A macro-F1 | k = 0 | k = 2 | k = 20 |
|---|---|---|---|
| WavLM Large (Phase 3) | 0.800 ± 0.002 | 0.729 ± 0.014 | 0.849 ± 0.004 |
| Early fusion: WavLM Large ‖ `both` | 0.798 ± 0.001 | 0.727 ± 0.012 | 0.847 ± 0.003 |
| Late: WavLM Large + SVM | 0.776 ± 0.001 | 0.722 ± 0.009 | 0.834 ± 0.001 |
| Late: WavLM Large + TGAT | 0.768 ± 0.002 | 0.722 ± 0.008 | 0.822 ± 0.003 |
| Late: WavLM Large + TGAT + SVM | 0.749 ± 0.003 | 0.706 ± 0.006 | 0.800 ± 0.001 |
| WavLM Base+ (Phase 3) | 0.772 ± 0.003 | 0.711 ± 0.003 | 0.830 ± 0.004 |
| Early fusion: WavLM Base+ ‖ `both` | 0.769 ± 0.001 | 0.709 ± 0.006 | 0.827 ± 0.002 |

Paired Δ against WavLM alone, over all 60 (checkpoint × protocol × k × seed) cells per system:

| System | mean Δ | range | cells with Δ > 0 |
|---|---|---|---|
| Early fusion | −0.002 | −0.009 … +0.005 | 16 / 60 |
| Late WavLM+SVM | −0.014 | −0.028 … −0.001 | 0 / 60 |
| Late WavLM+TGAT | −0.020 | −0.037 … 0.000 | 1 / 60 |
| Late WavLM+TGAT+SVM | −0.035 | −0.053 … −0.014 | 0 / 60 |

Cross-corpus at k = 20: early fusion −0.010 to −0.034, late WavLM+SVM −0.042 to −0.088
(see `summary.md`).

### Findings (negative result)

1. **The graph/prosodic features add no information beyond frozen WavLM.** Early fusion, where
   the head is given both and can learn to ignore the extra block, is level with WavLM alone
   (mean −0.002; formal test in Phase 5).
2. **Unweighted late fusion hurts** in 179 of 180 cells (the exception is +0.0004). The weaker systems (0.6–0.67) pull the
   average down. Tuning fusion weights could reduce the loss, but weights tuned on test folds
   would be leakage. A nested tuning scheme was not pre-registered and was not run.
3. Fusion also does not improve cross-corpus robustness; it makes it slightly worse.
4. This contradicts the project's original hypothesis that graph features complement deep
   representations, at least for frozen WavLM on acted English speech. The graph pipeline
   remains useful as a light, interpretable model, for example for the CPU-only live bot.

---

## Phase 5 — Statistics and ablations (EXP-005)

### 5a. Significance of the main conclusions

`research/results/phase5/stats.md`, from `research/phase5_stats.py`, with the comparison family
fixed in `research/configs/phase5.json` before running. Method: speaker-level cluster bootstrap
(2000 resamples, speakers resampled within each corpus) for 95% CIs, and a paired speaker-level
permutation test (5000 permutations) with Holm correction over all 16 comparisons. Macro-F1 is
averaged over the 3 calibration seeds inside every resample. The minimum attainable p is 0.0002.

| Comparison (Protocol A unless noted) | Δ macro-F1 [95% CI] | p (Holm) |
|---|---|---|
| WavLM Large k20 vs TGAT+SVM k20 | +0.177 [+0.164, +0.190] | 0.003 |
| WavLM Large k0 vs TGAT+SVM k0 | +0.183 [+0.167, +0.200] | 0.003 |
| WavLM Base+ k20 vs TGAT+SVM k20 | +0.158 [+0.147, +0.171] | 0.003 |
| WavLM Large vs Base+ (k20 / k0) | +0.019 [+0.012, +0.026] / +0.028 [+0.020, +0.037] | 0.003 / 0.003 |
| TGAT+SVM vs SVM both (k20) | +0.028 [+0.022, +0.035] | 0.003 |
| **Leaky personalise vs leak-free k20 (SVM both)** | **+0.025 [+0.018, +0.033]** | 0.003 |
| Calibration k20 vs k0: SVM / TGAT+SVM / WavLM-L | +0.044 / +0.055 / +0.048 | 0.003 each |
| Calibration k2 vs k0 (WavLM-L) | −0.072 [−0.088, −0.056] | 0.003 |
| Early fusion vs WavLM-L (k20) | −0.002 [−0.006, +0.002] | 0.333 (n.s.) |
| Early fusion vs WavLM-B+ (k20) | −0.003 [−0.008, +0.001] | 0.333 (n.s.) |
| Late WavLM+SVM vs WavLM-L (k20) | −0.015 [−0.021, −0.008] | 0.003 |
| Cross CREMA-D→RAVDESS: WavLM-L vs SVM (k20) | +0.264 [+0.224, +0.304] | 0.003 |
| Cross RAVDESS→CREMA-D: WavLM-L vs SVM (k20) | +0.200 [+0.183, +0.215] | 0.003 |

All Phase 2–4 conclusions hold at the speaker level. The leak inflation, the calibration gain
at k = 20 and the small-k dip are all significant. Fusion gives no significant gain.

### 5b. Ablations (`research/results/phase5/ablations.md`)

Protocol A, same clips as Phases 2–3; Δ paired against the reported configuration.

| Ablation | SVM on `both` | WavLM Base+ |
|---|---|---|
| No variance shrinkage (n0 = 0), k = 2 / 5 / 20 | −0.203 / −0.047 / −0.003 | −0.448 (unstable) / −0.016 / −0.002 |
| Stronger variance shrinkage (n0 = 20) | within ±0.003 | within ±0.002 |
| **Mean shrinkage m0 = 5**, k = 2 / 5 / 10 / 20 | **+0.070 / +0.027 / +0.009 / +0.001** | **+0.080 / +0.019 / +0.007 / 0.000** |
| Mean shrinkage m0 = 20, k = 2 / 20 | +0.071 / −0.008 | +0.066 / −0.011 |
| Layers: uniform average instead of learned | — | −0.004 (k0), −0.001 (k20) |
| Layers: last layer only | — | −0.057 (k0), −0.060 (k20) |
| Pooling: mean only (no std) | — | −0.002 (k0, k20) |
| Fold partition: 2 other speaker-to-fold assignments | −0.010 … −0.001 | −0.001 … +0.007 |

### Findings

1. **The small-k dip is caused by noisy speaker means and can be fixed.** Shrinking the speaker
   mean toward the training-speaker mean (m0 = 5) turns k = 2 from harmful (−0.07) into neutral
   or better: SVM 0.603 vs 0.600 at k = 0; WavLM Base+ 0.790 vs 0.772 at k = 0. The calibration
   curve then rises with k (WavLM Base+: 0.772, 0.790, 0.801, 0.818, 0.831 for k = 0, 2, 5,
   10, 20), and nothing is lost at k = 20. This is an ablation result. The reported Phase 2–4
   numbers keep the pre-registered m0 = 0. m0 = 5 is the recommended setting for later phases
   and the deployed bot, and it should be confirmed on new data (Phase 6/7) rather than
   re-scored on these folds.
2. Variance shrinkage is essential at small k: without it, k = 2 collapses (SVM 0.329; WavLM
   unstable, 0.26 ± 0.17). Its exact strength hardly matters (n0 = 5 vs 20).
3. For frozen WavLM, using many layers matters more than learning their weights. A uniform
   average is as good as learned weights. The last layer alone loses about 0.06.
4. Std pooling adds almost nothing (−0.002 without it).
5. The fold partition changes results by at most 0.01, small next to every effect reported above.

---

## Phase 6 — Multilingual corpora, within-corpus (EXP-006)

Corpora, licences and checksums: `research/PHASE6_DATA.md`. Config (fixed before the run):
`research/configs/phase6.json`. Full tables and confusion matrices: `research/results/phase6/summary.md`.
The models and hyperparameters are exactly those of Phases 2–3 and were not tuned on these
corpora. Speaker-independent GroupKFold(6), Protocol A (n0 = 5, m0 = 0, as pre-registered).

### Macro-F1 (mean ± SD over calibration seeds; rows of a corpus share the same clips)

| Corpus (language) | Model | all clips, k = 0 | k = 0 | k = 2 | k = 5 | k = 10 | k = 20 |
|---|---|---|---|---|---|---|---|
| CaFE (fr-CA), 12 spk | SVM both | 0.453 | 0.451 ± 0.013 | 0.450 ± 0.009 | 0.513 ± 0.019 | 0.544 ± 0.004 | 0.555 ± 0.019 |
| | WavLM Base+ | 0.648 | 0.649 ± 0.008 | 0.625 ± 0.020 | 0.657 ± 0.016 | 0.730 ± 0.008 | 0.752 ± 0.004 |
| | WavLM Large | 0.717 | 0.713 ± 0.018 | 0.665 ± 0.026 | 0.727 ± 0.010 | 0.787 ± 0.010 | **0.806 ± 0.005** |
| SUBESCO (bn), 20 spk | SVM both | 0.601 | 0.601 ± 0.002 | 0.542 ± 0.011 | 0.622 ± 0.016 | 0.641 ± 0.015 | 0.652 ± 0.011 |
| | WavLM Base+ | 0.768 | 0.769 ± 0.001 | 0.683 ± 0.050 | 0.792 ± 0.007 | 0.815 ± 0.002 | 0.841 ± 0.005 |
| | WavLM Large | 0.810 | 0.811 ± 0.001 | 0.717 ± 0.040 | 0.828 ± 0.012 | 0.859 ± 0.006 | **0.880 ± 0.005** |
| Emozionalmente (it), 431 spk | SVM both | 0.515 | 0.528 ± 0.002 | — | 0.516 ± 0.004 | 0.535 ± 0.006 | — |
| | WavLM Base+ | 0.776 | 0.796 ± 0.005 | — | 0.792 ± 0.014 | 0.816 ± 0.006 | — |
| | WavLM Large | 0.804 | 0.822 ± 0.001 | — | 0.811 ± 0.007 | **0.841 ± 0.008** | — |

Emozionalmente k-grid: pool 10, scored on the 166 speakers with more than 10 clips (4036 clips;
181 speakers have at least 10, but 15 of them have exactly 10 and so no clip left to score);
"all clips" covers all 431 speakers.

### Findings

1. **The English conclusions replicate in French, Bangla and Italian.** Frozen WavLM beats the
   hand-crafted SVM by +0.17 to +0.29 macro-F1 at k = 0, and Large beats Base+ by +0.03 to +0.06.
2. **k-shot calibration helps at k ≥ 10 in every language**: WavLM Large +0.093 (CaFE),
   +0.069 (SUBESCO) and +0.019 (Emozionalmente, k = 10).
3. **The small-k dip under the pre-registered m0 = 0 also replicates**: k = 2 lowers scores on
   CaFE (WavLM only; the SVM is flat) and SUBESCO, and k = 5 on Emozionalmente. This is the setting that Phase 5 found mean
   shrinkage fixes. A confirmatory test on these new corpora follows (Step 6.2).
4. The hand-crafted pipeline transfers poorly to other languages (CaFE 0.45, Emozionalmente 0.52),
   while WavLM stays at 0.65–0.81 without calibration.
5. Emozionalmente's evaluators reached 66% UAR on the 7-class labels (corpus README). Our 4-class
   task is easier, so the WavLM UAR of about 0.82 is not comparable with that figure.

### Limitations

- Acted or simulated emotions in every corpus. CaFE has only 12 speakers, so its estimates are noisy.
- The mapping of surprise to happy is a convention, not validated.
- WavLM was pre-trained on English. Possible exposure to these corpora in pre-training is unknown.

### Step 6.2 — Confirmatory test of mean shrinkage on the new corpora (EXP-006c)

Pre-registered in `research/configs/phase6.json` (commit `bb58810`) **before** any m0 run on these
corpora, as a held-out test of the Phase 5 recommendation (m0 = 5). Paired on identical clips and
calibration draws; full table in `research/results/phase6/confirm.md`.

| Corpus | System | smallest k: Δ [95% CI], p_Holm (H1) | largest k: Δ [95% CI] (H2) |
|---|---|---|---|
| CaFE | SVM both | k=2: +0.031 [−0.011, +0.077], 0.257 (n.s.) | k=20: −0.009 [−0.026, +0.011] |
| CaFE | WavLM Base+ | k=2: +0.051 [+0.016, +0.091], 0.037 | k=20: −0.006 [−0.020, +0.012] |
| SUBESCO | SVM both | k=2: +0.083 [+0.065, +0.103], 0.001 | k=20: +0.005 [−0.003, +0.014] |
| SUBESCO | WavLM Base+ | k=2: +0.102 [+0.075, +0.131], 0.001 | k=20: −0.004 [−0.012, +0.003] |
| Emozionalmente | SVM both | k=5: +0.023 [+0.008, +0.037], 0.009 | k=10: +0.021 [+0.009, +0.033] |
| Emozionalmente | WavLM Base+ | k=5: +0.033 [+0.021, +0.044], 0.001 | k=10: +0.017 [+0.009, +0.024] |

- **H1 is confirmed in 5 of 6 tests.** The exception is CaFE SVM, which points the same way but
  is not significant with only 12 speakers.
- **H2 (no cost at the largest k) holds by point estimate on CaFE and SUBESCO** (|Δ| ≤ 0.009).
  On CaFE the CIs are wider than ±0.01 because there are so few speakers. On Emozionalmente the
  largest k is only 10 and m0 = 5 still helps (+0.02), so H2 fails there, but in the favourable
  direction.
- Conclusion: mean shrinkage of the speaker mean is a robust, language-independent fix for
  few-shot calibration. It never hurts significantly and helps substantially at small k.
  (Phase 7 later limited this to same-language training: see §Phase 7, finding 8.)
  It was recommended for the deployed bot, but the Phase 9 simulation did not support that.

## Phase 7 — Cross-language evaluation (EXP-007)

Pre-registered in `research/configs/phase7.json` (commit `1149f13`) before any Phase 7 run.
Full tables, UAR, per-emotion recalls and confusion matrices: `research/results/phase7/summary.md`;
tests: `stats.md`; feature stability: `stability.md`. Nothing was tuned on any target, and no
labelled target-language clip was used for training or selection.

What each number means: **zero-shot language transfer** = the target language is absent from
training and k = 0. **k > 0** = the same models plus k unlabelled clips of each target speaker, used
only for that speaker's mean and variance. **Same-language reference** = speaker-independent
GroupKFold(6) trained on labelled clips of other speakers of the target language, scored on the same clips.

### Zero-shot macro-F1 (k = 0, mean over 3 evaluation draws)

| System | English | French (CaFE) | Bangla (SUBESCO) | Italian (Emoz.) | **Mean of 4 languages** | Same-language mean | RAVDESS (LOCO) | CREMA-D (LOCO) |
|---|---|---|---|---|---|---|---|---|
| SVM plain (34) | 0.287 | 0.404 | 0.282 | 0.329 | **0.325** | 0.509 | 0.432 | 0.260 |
| SVM graph (183) | 0.340 | 0.433 | 0.343 | 0.364 | **0.370** | 0.509 | 0.389 | 0.325 |
| SVM plain + graph | 0.330 | 0.481 | 0.366 | 0.366 | **0.386** | 0.545 | 0.430 | 0.302 |
| SVM eGeMAPS (88) | 0.316 | 0.444 | 0.370 | 0.349 | **0.370** | 0.541 | 0.434 | 0.273 |
| TGAT | 0.342 | 0.441 | 0.329 | 0.342 | **0.363** | 0.498 | 0.380 | 0.317 |
| WavLM Base+, MLP | 0.505 | 0.719 | 0.639 | 0.608 | **0.618** | — | 0.615 | 0.457 |
| WavLM Large, linear | 0.504 | 0.784 | 0.675 | 0.552 | **0.629** | — | 0.720 | 0.487 |
| WavLM Large, MLP | 0.524 | 0.809 | 0.692 | 0.584 | **0.652** | 0.785 | 0.687 | 0.535 |
| WavLM Large + graph | 0.528 | 0.796 | 0.692 | 0.580 | **0.649** | — | 0.690 | 0.502 |
| WavLM Large + TGAT | 0.589 | 0.720 | 0.660 | 0.580 | **0.637** | — | 0.677 | 0.581 |
| Shuffled labels (control) | 0.205 | 0.159 | 0.242 | 0.195 | 0.200 | — | — | — |

English = RAVDESS + CREMA-D, both held out. The LOCO columns keep the other English corpus in training.

### With unlabelled speaker calibration at the largest k (20; 10 for Emozionalmente), m0 = 5

| System | English | French | Bangla | Italian | Mean | Mean gain over k = 0 |
|---|---|---|---|---|---|---|
| SVM graph | 0.360 | 0.442 | 0.433 | 0.379 | 0.403 | +0.033 |
| SVM eGeMAPS | 0.423 | 0.477 | 0.477 | 0.423 | 0.450 | +0.080 |
| TGAT | 0.353 | 0.479 | 0.466 | 0.408 | 0.427 | +0.063 |
| WavLM Large, MLP | 0.660 | 0.823 | 0.746 | 0.723 | **0.738** | +0.086 |
| WavLM Large + TGAT | 0.626 | 0.792 | 0.704 | 0.673 | 0.699 | +0.062 |
| WavLM Large, same-language reference | 0.847 | 0.809 | 0.880 | 0.861 | 0.849 | +0.064 |

### Pre-registered tests (speaker bootstrap 95% CI, paired permutation, Holm over 11)

| Test | A | B | Δ [95% CI] | p_Holm |
|---|---|---|---|---|
| P1 graph vs eGeMAPS | 0.370 | 0.370 | +0.000 [−0.024, +0.025] | 1.000 |
| P2 plain+graph vs plain | 0.386 | 0.325 | +0.060 [+0.043, +0.076] | 0.002 |
| P3 TGAT vs eGeMAPS | 0.363 | 0.370 | −0.006 [−0.028, +0.018] | 1.000 |
| P4 WavLM-L+graph vs WavLM-L | 0.649 | 0.652 | −0.003 [−0.012, +0.005] | 1.000 |
| P5 WavLM-L+TGAT vs WavLM-L | 0.637 | 0.652 | −0.015 [−0.025, −0.005] | 0.400 |
| P6 WavLM-L vs eGeMAPS | 0.652 | 0.370 | +0.282 [+0.259, +0.308] | 0.002 |
| P7 WavLM-L, largest k vs k = 0 | 0.738 | 0.652 | +0.086 [+0.074, +0.099] | 0.002 |
| P8 eGeMAPS, largest k vs k = 0 | 0.450 | 0.370 | +0.080 [+0.064, +0.098] | 0.002 |
| P9 m0 = 5 vs 0, smallest k (WavLM-L) | 0.706 | 0.649 | +0.057 [+0.045, +0.068] | 0.002 |
| P10 m0 = 5 vs 0, largest k (WavLM-L) | 0.738 | 0.735 | +0.003 [−0.001, +0.008] | 1.000 |
| P11 robustness: graph loss vs eGeMAPS loss | — | — | +0.033 [+0.006, +0.060] | 0.133 |

### Answer to the central question: the hypothesis is not supported

The pre-registered rule required P1 or P3, **and** P11, to be significantly positive. None is.

1. **Graph features do not transfer better than eGeMAPS.** Their zero-shot scores are equal
   (0.370 each) and TGAT is no better (0.363).
2. **Graph features add nothing to WavLM across languages** (P4, P5). This repeats the Phase 4 result.
   The bootstrap CI of P5 lies below zero but its permutation p is 0.080 before correction, so the
   loss is not claimed as established. The effect is mixed: WavLM + TGAT gains +0.065 on English and
   loses 0.089 on CaFE (uncorrected per-target values).
3. **There is one positive graph result:** adding graph features to the 34 plain features helps
   (+0.060, P2). They carry some transferable information that the small plain set lacks, but not more
   than a standard 88-feature set has.
4. **P11 points in the predicted direction but does not survive correction.** Graph features lose 0.139
   when the language changes and eGeMAPS loses 0.172. The graph set starts from a lower
   same-language score (0.509 vs 0.541), so a smaller drop does not mean a better system.
5. **Emotion effects are less consistent across languages for graph features** (descriptive). The mean
   cross-language correlation of effect vectors is 0.41 (graph), 0.45 (graph edges only), 0.59 (plain)
   and 0.64 (eGeMAPS). Split-half reliability inside a corpus is 0.82, 0.84, 0.92 and 0.90, so lower
   reliability may explain part of this gap, not obviously all of it.

### Other findings

6. **WavLM is by far the strongest zero-shot system** (+0.282 over eGeMAPS). It still loses 0.133 on
   average against the same-language reference (0.652 vs 0.785).
7. **Unlabelled speaker calibration helps across languages**: +0.086 for WavLM-L and +0.080 for eGeMAPS.
   The WavLM gain on CaFE alone is small and uncertain (+0.014 [−0.013, +0.052]).
8. **Mean shrinkage is not free on every target.** m0 = 5 helps at the smallest k on average (P9) and is
   neutral at the largest k on average (P10). On English it is worse for WavLM-L from k = 5 on (k = 20:
   −0.024 [−0.029, −0.018]). This is the risk named in the pre-registration: the prior comes from the
   source languages. The Phase 6 statement that it "never hurts significantly" and is
   "language-independent" holds for same-language training only.
9. **English is the hardest target.** Failure patterns of zero-shot WavLM-L differ by language: English
   "sad" has recall 0.27 and is mostly called calm (0.45); Italian "happy" has recall 0.47 and is mostly
   called stressed (0.27); Bangla "stressed" is often called happy (0.27). On CaFE all recalls are ≥ 0.73.
10. CaFE zero-shot (0.809) is above its same-language reference (0.707). The reference trains on only
    10 speakers, while the cross-language model trains on 22,784 clips. Amount of data and language are
    confounded in that comparison.

### Limitations

- Conditional on four languages and five acted corpora. A language is confounded with its corpus
  (recording, actors, sentences, emotion definitions), so "language effect" here means language + corpus.
- Same-language and cross-language training sets differ in size, which affects every
  cross-vs-same-language comparison, including P11.
- CaFE has 12 speakers; its per-target values are uncertain.
- Zero-shot here means no target-language emotion data. WavLM was pre-trained on English speech, and any
  exposure to these corpora is unknown.
- Calibration clips are drawn from all emotions (Protocol A), which a deployed system cannot guarantee.

Checks: 1,480 records, no duplicates, no non-finite prediction; shuffled-label control at chance
(UAR 0.249); the same-language SVM reproduces the Phase 6 predictions exactly (Emozionalmente, k = 0)
and the same-language WavLM-L scores are within 0.01 of Phase 6.

## Phase 8 — Naturalistic speech

Not run. IEMOCAP and MSP-Podcast need an agreement from the owner or their institution. See `PHASE8_ACCESS.md`.

## Phase 9 — Chatbot validation (EXP-009)

Separate from the SER claims; full report in `PHASE9_CHATBOT.md`. In a streaming simulation the deployed mood
reader scores 0.675 macro-F1 on unseen acted English speakers and 0.39–0.48 on the other languages. Shrinking the
live baseline does not help (−0.007 [−0.014, 0.000], p = 0.051). Six defects in privacy, storage, error handling
and distress handling were found and fixed.
