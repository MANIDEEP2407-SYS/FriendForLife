# Phase 0 — Repository audit

Branch: `research/leakage-free-ser` (forked from `main` @ `9691d77`). Audit date: 2026-12-14.
No original source file was modified during Phase 0.

## 1. Repository architecture map

| File | Role | Notes |
|---|---|---|
| `mood_graph.py` | Feature extraction (frame features, plain stats, graph features), Welford `Baseline`, live `analyse()` for the bot | Shared by everything else |
| `train_mood.py` | Recording list, feature cache, `personalise()`, SVM / GradBoost, 6-fold `GroupKFold`, cross-corpus test, saves `models/mood_model.joblib`, writes `results.md` | Training **and** evaluation **and** deployment-model export in one `main()` |
| `tgat.py` | Window-graph data, Temporal GAT model, its own `personalise()`, CV, SVM+TGAT late fusion, cross-corpus test, saves `models/tgat.pt`, writes `results_tgat.md`; `live_proba()` for the bot | Imports `train_mood` for folds, labels, SVM |
| `friend_bot.py` | Chatbot (Ollama/Qwen, faster-whisper, Kokoro TTS, DuckDuckGo search, DPAPI-encrypted memory); `read_mood()` fuses `mood_graph.analyse` + `tgat.live_proba` | Engineering component, not research code |
| `results.md`, `results_tgat.md` | Historical results (overwritten on every run) | Kept unchanged as historical record |
| `requirements.txt` | Unpinned deps | **Missing `torch`** |
| `data/` (git-ignored) | RAVDESS speech (24 actors × 60 = 1440 wav), CREMA-D (91 actors, 7442 wav), caches `features_all.npz`, `windows_all.npz`, logs | |
| `models/` (git-ignored) | `mood_model.joblib`, `tgat.pt`, Kokoro weights | |

There are no tests, no configuration files, no seeds file, and no experiment tracking.
Environment used here: Python 3.12.10, torch 2.11.0+cu128 (CUDA available), scikit-learn 1.10.0, numpy 2.5.5, librosa 1.0.1, 24 CPU threads.

## 2. Data flow (audio → prediction)

1. **Recording list** (`train_mood.list_recordings`): RAVDESS filename field 3 → emotion, field 7 → actor (ids 1–24); CREMA-D `actor_sentence_emotion_level` → actor (ids 1001–1091, no clash). Sorted, fixed order.
2. **Label mapping to 4 "moods"**: calm (RAVDESS neutral+calm, CREMA NEU), happy/excited (RAVDESS happy+surprised, CREMA HAP), sad/down (sad), stressed/upset (angry, fearful, disgust). Counts: calm 1375, happy 1655, sad 1463, stressed 4389 (49 %).
3. **Per-utterance preprocessing** (`mood_graph.frame_features`): load at 16 kHz → `librosa.effects.trim(top_db=30)` → drop if < 0.3 s → peak-normalise → STFT (512/160). 15 frame-level tracks at 10 ms: YIN pitch (unvoiced = NaN), jitter, RMS dB, shimmer, ZCR, centroid, bandwidth, roll-off, flatness, MFCC 1–6. Extras: voiced ratio, pause ratio, onset rate, **duration**.
4. **Utterance features**
   - `plain` (34): mean + std of 15 tracks + 4 extras.
   - `graph` (183): 105 signed Pearson edges, weighted degree / clustering / eigenvector centrality on |r| ≥ 0.3 graph (45), density + #components (2), per-0.5 s-window slope and std of each track (30), correlation drift between halves (1). NaNs filled with per-track median before correlation.
   - `both` (217) = concat.
5. **Window graphs for TGAT** (`tgat.window_graphs`): 0.5 s windows, 0.25 s hop, at most 16 windows (≈4.25 s — longer clips are truncated); per node [mean, std, min, max, last−first]; per-window 15×15 correlation as edge bias.
6. **Normalisation**: "general" = StandardScaler fitted on training fold (SVM) / train-fold window stats (TGAT). "personal" = `personalise()` (see §3).
7. **Models**: SVC(RBF, C=10, balanced) in a pipeline with StandardScaler; HistGradientBoosting (300 it, lr 0.05, balanced). TGAT: Linear(5→64)+node-id → 2 dense GAT layers with |corr| edge bias → node attention readout → BiGRU → masked time attention → MLP; AdamW 3e-3, 40 epochs, cosine, label smoothing, noise aug; early stopping on ~10 % of training speakers; seeds (0, 1) averaged.
8. **Evaluation**: `GroupKFold(n_splits=6)` on actor id (no shuffle; one partition). Fusion = mean of TGAT probabilities and softmax(SVM decision function).
9. **Deployment** (`friend_bot.read_mood`): `mood_graph.analyse` (saved GradBoost "both" model, general until 15 utterances in the user's Welford baseline, then personal) averaged with `tgat.live_proba` (personal after 60 windows). Baselines are updated *after* prediction (causal).

## 3. Leakage audit

| ID | Severity | Where | Finding |
|---|---|---|---|
| **L1** | **Critical** | `train_mood.personalise`, `tgat.personalise`; used in CV, cross-corpus, the SVM partner of the fusion, and the TGAT cross-corpus test | Per-speaker mean/std are computed from **all** clips of each speaker, including every clip of a held-out test speaker that is then evaluated. No labels are read, but in RAVDESS (60 clips, fixed emotion design) and CREMA-D (≈82 clips, ≈ equal per emotion) the speaker mean is an emotion-balanced centroid and the std reflects the speaker's full acted emotional range. The test clip's own value is also in its own normalisation statistics. This is transductive test-time information that a live user never provides. All "personal" numbers (0.633 → 0.686) are affected. |
| **L2** | High | `train_mood.main`, `tgat.main` | Model selection on test folds: the "best" configuration is chosen by out-of-fold macro-F1 over the same folds that are reported, then reused for the cross-corpus test and for deployment. The SVM+TGAT fusion was proposed after the CV table was seen. TGAT hyper-parameters (epochs, lr, h=64, window sizes) have no recorded tuning protocol; whether they were tuned on these folds cannot be verified. No nested CV or held-out validation split exists. |
| **L3** | Medium | `train_mood.main` cross-corpus | Cross-corpus configuration is selected on pooled CV that contains the target corpus. |
| **L4** | Medium (confound, not leakage) | Corpus design | Speaker-independent but **not text-independent**: CREMA-D uses 12 sentences and RAVDESS 2 statements for every speaker. Duration and onset-rate features co-vary with sentence. Results must be described as speaker-independent, text-dependent. |
| L5 | Low | `load_features`, `load_data` | Feature caches are validated only by clip count, so a code change would silently reuse stale features. Checked: 200 random clips re-extracted with current code match the cache (max relative difference 7.0e-4; 197/200 within 1e-4). |
| — | No leakage found | StandardScaler inside the pipeline; TGAT general normalisation fitted on `tr` only; TGAT early-stopping speakers drawn from training speakers only; speaker ids disjoint across corpora; per-utterance trim/peak normalisation is utterance-local | |

## 4. Methodological weaknesses (non-leakage)

1. **One fold partition, little variance estimation**: GroupKFold without shuffling; SVM/GradBoost are deterministic, so their numbers have no uncertainty estimate. TGAT: only 2 seeds (the `load_live` docstring says 3). No CIs, no paired tests.
2. **Non-standard label space**: 4 "moods" merging anger+fear+disgust and happy+surprised (RAVDESS), calm+neutral. Not comparable with published RAVDESS 8-class or CREMA-D 6-class results; class imbalance (49 % stressed/upset).
3. **Pooled CV dominated by CREMA-D** (84 % of clips); each fold holds only 3–5 RAVDESS speakers, so the per-corpus RAVDESS F1 is noisy.
4. **Metrics**: only macro-F1 and accuracy; no UAR, weighted-F1, per-class P/R in the reports.
5. **"Graph" claim is weak in the historical table**: `graph` alone is not better than `plain` (0.558 vs 0.565, general SVM). The evidence for graph information is `both` > `plain` (0.601 vs 0.565), and the 105 edges are correlation statistics that a non-graph classifier could also use. Phase 5 ablations need to separate "relationship statistics" from "graph structure".
6. **Evaluated system ≠ deployed system**: the 0.686 fusion is SVM + TGAT; the bot fuses the saved **GradBoost** model with TGAT. The personal models are trained on full-speaker-normalised data, but live they receive features normalised by a running baseline over ≥ 15 utterances of unknown emotional mix.
7. **TGAT truncation** at 16 windows (4.25 s).
8. **Reproducibility**: no config files; `results*.md` and models are overwritten by each run; no commit hash recorded; `requirements.txt` unpinned and missing `torch`.
9. **Runtime anomaly**: in `data/tgat.log` the personal CV took ≈ 31 200 s against ≈ 470 s for general CV with the same code path. Re-run here: personal CV took ≈ 300 s, so the historical figure was environmental (e.g. machine sleep), not a code issue.

## 5. Calibration feasibility (input to Phase 1)

| Corpus | Clips / speaker | Neutral / speaker | Calm / speaker |
|---|---|---|---|
| RAVDESS | 60 | **4** | 8 |
| CREMA-D | 76–82 | 11–12 | — |

Protocol A (label-independent, random k) is feasible for k ∈ {0, 2, 5, 10, 20} on both corpora.
Protocol B (neutral-only) is feasible only for k ≤ 4 on RAVDESS and k ≤ 11 on CREMA-D. k = 5/10/20 cannot be run as specified (see decisions in `RESEARCH_LOG.md`).

Fold composition (current GroupKFold): 19–20 speakers per fold, 3–5 RAVDESS and 15–16 CREMA-D.

## 6. Prioritised issue list

| Priority | Issue | Phase |
|---|---|---|
| P0 | L1 transductive `personalise()` in both pipelines | 1 |
| P0 | Calibration/evaluation split, calibration clips excluded from metrics, isolation tests | 1 |
| P1 | L2/L3: no validation protocol; selection on test folds. Freeze configs; nested/inner-speaker validation for any tuning | 1–2 |
| P1 | Multi-seed, multi-partition evaluation; paired statistics | 2, 5 |
| P1 | Full metric set (UAR, weighted-F1, per-class, confusion) | 2 |
| P2 | Text-dependence confound (L4): add sentence-disjoint analysis where possible | 5 |
| P2 | Separate "relationship statistics" from "graph structure" in ablations | 5 |
| P2 | Deployment/evaluation mismatch (GradBoost vs SVM fusion; running baseline) | 9 |
| P3 | Config files, pinned environment, cache keyed on code hash, add `torch` to requirements | 1–2 |
| P3 | Standard label spaces (CREMA-D 6-class, RAVDESS 8-class) for literature comparability | 2/6 |
