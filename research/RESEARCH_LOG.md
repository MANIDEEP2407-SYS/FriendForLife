# Research log

Branch: `research/leakage-free-ser`. Remote: `origin` (GitHub `FriendForLife`).

## Phase checklist

| Phase | Not started | In progress | Impl. complete | Tests passed | Results verified | Docs complete | Commit | Push verified |
|---|---|---|---|---|---|---|---|---|
| 0 Audit & baseline reproduction | | | [x] | n/a (no code under test) | [x] | [x] | [x] `62e2eef` | [x] |
| 1 Leakage-free calibration | | | [x] | [x] 35/35 | smoke only (full runs = Phase 2) | [x] | [x] `336930f` | [x] |
| 2 Leak-free reproduction | | | [x] | [x] 35/35 (unchanged) | [x] | [x] | [x] `3d07453` | [x] |
| 3 WavLM baseline | | | [x] | [x] 46/46 | [x] | [x] | [x] `ba07873` | [x] |
| 4 WavLM + graph fusion | | | [x] | [x] 50/50 | [x] | [x] | [x] `5d6d4e4`, `8e0c2c6` | [x] |
| 5 Ablations & statistics | | | [x] | [x] 56/56 | [x] | [x] | [x] `249f9e0` | [x] |
| 6 Multilingual datasets | | | [x] | [x] 61/61 | [x] | [x] | [x] `733eab0`, `bb58810`, `e0936b0` | [x] |
| 7 Cross-language generalisation | | | [x] | [x] 74/74 | [x] | [x] | [x] `1149f13`, `f64d048`, `6e97406` | [x] |
| 8 Naturalistic validation | **blocked: no dataset access** | | | | | [x] access check | [x] `a7ccadb` | [x] |
| 9 Chatbot validation | | | [x] | [x] 127/127 | [x] | [x] | [x] `5782a8f` | pending (GitHub sign-in) |
| 10 Manuscript | | | [x] draft | tables checked against records | owner review pending | [x] | [x] this commit | pending (GitHub sign-in) |

---

## Step 0.1 — Repository audit and historical baseline reproduction

**Step name:** Phase 0 audit and reproduction

**Files changed:** `research/PHASE0_AUDIT.md`, `research/phase0_reproduce.py`,
`research/results/phase0_*.json`, `research/logs/phase0_*.log`, `research/RESEARCH_LOG.md`,
`research/EXPERIMENT_TRACKER.md`, `research/METHODOLOGY.md`, `research/RESULTS.md`,
`research/CHANGELOG.md`. No original source file changed.

**Implementation summary:** Architecture map, data-flow trace, leakage audit, issue list
(`PHASE0_AUDIT.md`). Reproduction script that calls the original functions unchanged and
writes JSON results with extra metrics, without touching `models/` or `results*.md`.

**Tests executed:** (1) feature-cache consistency: 200 random clips re-extracted with current
code vs `data/features_all.npz`; (2) full re-run of the original CV evaluations (EXP-000a/b).

**Test results:** see `RESULTS.md` §Historical reproduction and `EXPERIMENT_TRACKER.md`.

**Known limitations:** Reproduced numbers inherit leakage L1/L2 by design; they are historical
only. Single fold partition.

**Commit hash:** `62e2eef99cf32a73d7103f0c88decf6805558d7a`

**Push status:** pushed to `origin/research/leakage-free-ser`; verified with `git ls-remote` (remote head = `62e2eef`).

**Next step:** Phase 1 (pending the decisions listed below).

## Phase 1 decisions (chosen by the project owner on 2026-12-14)

Chosen: 1 → (b) matched k-shot; 2 → (a) feasible k only; 3 → (b) common evaluation set.

Options as presented:

1. **Training-speaker normalisation under k-shot calibration.** Test speakers will be
   normalised with k-clip statistics. Training speakers can be normalised (a) with their full
   statistics as today (train/test mismatch), or (b) with k-clip statistics sampled the same way
   (matched; recommended), optionally re-sampled per epoch for TGAT.
2. **Protocol B with too few neutral clips.** RAVDESS has 4 neutral clips per speaker,
   CREMA-D 11–12. Options: (a) report Protocol B only for k ∈ {2, 4} (RAVDESS) / k ≤ 10
   (CREMA-D) and mark larger k infeasible; (b) treat RAVDESS "calm" as neutral (12 clips),
   documented as a deviation.
3. **Evaluation set under calibration.** Calibration clips are removed from evaluation, so the
   evaluated set differs between k values. Options: (a) per-k evaluation sets (simple);
   (b) a common evaluation set: for each speaker remove the max-k (20) pool first and draw all
   smaller k from that pool, so every k is scored on identical clips (recommended for paired
   comparison).

---

## Step 1.1 — Leakage-free k-shot calibration

**Step name:** Phase 1 calibration module, pipeline integration and isolation tests

**Files changed:** `calibration.py` (new), `train_mood.py`, `tgat.py`, `tests/test_calibration.py`
(new), `tests/test_tgat_calibration.py` (new), `research/phase0_reproduce.py`,
`research/phase1_smoke.py` (new), `requirements.txt`, research docs.

**Implementation summary:** see `CHANGELOG.md` Phase 1 and `METHODOLOGY.md` §Leakage-free
k-shot calibration. Owner decisions applied: matched k-shot normalisation for training
speakers, Protocol B only at feasible k, and a common evaluation set across k.

**Tests executed:** `python -m pytest tests -q` (35 tests: 7 required isolation properties for
the SVM pipeline, equivalent TGAT window tests, Protocol B and insufficient-speaker handling,
constant/NaN features, determinism, metadata, GPU cache regression, leaky-function canaries);
`py_compile` on all changed modules; real-data smoke run (`research/phase1_smoke.py`).

**Test results:** 35 passed. Smoke run finished; common evaluation set sizes as expected
(A: 6582 clips, B: 7699 clips).

**Experimental results, if applicable:** smoke only, single calibration seed, not a reported
result (EXP-001 in the tracker). Full multi-seed evaluation is Phase 2.

**Known limitations:** TGAT end-to-end label-independence is covered by the shared calibration
code and window-statistics tests, not by a full TGAT training run in the test suite (too slow).
Training-speaker calibration is drawn once per calibration seed (not re-sampled per epoch). The
live bot normalises with an unshrunk running baseline, while the exported model uses n0 = 5
shrinkage (Phase 9 item).

**Commit hash:** `336930fd4d336ab274822787d889263dbdcf2c3c`

**Push status:** pushed to `origin/research/leakage-free-ser`, verified with `git ls-remote`.

**Next step:** Phase 2: full leak-free grid (feature sets × classifiers × k × protocol ×
calibration seeds; TGAT and fusion), mean ± SD.

---

## Step 2.1 — Leak-free reproduction grid

**Step name:** Phase 2 full leak-free evaluation (EXP-002)

**Files changed:** `research/results/phase2/{classical,cross,legacy,tgat}.jsonl`,
`research/results/phase2/summary.md`, `research/logs/phase2_cpu.log`,
`research/logs/phase2_tgat.log`, `.gitignore` (per-clip prediction files), research docs.
The runner and config were committed earlier in `6c79fdb`; no source code changed in this step.

**Implementation summary:** ran `research/phase2_run.py` parts `classical`, `cross`, `legacy`
(CPU, about 1 h, 24 threads) and `tgat` (GPU, about 2.9 h, 90 records), then `summary`.
The configuration was fixed in `research/configs/phase2.json` before any run, and nothing was
selected or tuned on the results.

**Tests executed:** `python -m pytest tests -q` before the commit. Record counts checked
(classical 180, legacy 36, cross 60, tgat 90). Both logs checked for tracebacks.

**Test results:** 35 passed; all records present; 0 tracebacks.

**Experimental results:** `RESULTS.md` §Phase 2. In short: the leak inflated personalised
macro-F1 by about 0.025–0.03, compared with honest k = 20 calibration on the same clips.
Leak-free calibration still helps at k = 20 (+0.04 to +0.055) but hurts at k = 2 (negative
result). Neutral-only calibration does not help at feasible k. The best leak-free model is
TGAT+SVM at k = 20: 0.672 ± 0.006 macro-F1.

**Known limitations:** single fold partition; the SD covers calibration draws only; no
significance tests yet (Phase 5); the mean is not shrunk at small k (Phase 5 ablation); acted
English corpora only. The per-clip predictions (`results/phase2/preds/*.npz`, 366 files,
about 14 MB) are kept locally for the Phase 5 paired statistics but are git-ignored as
generated files. They can be regenerated deterministically with the runner.

**Commit hash:** `3d07453b83e0f3fd5b0036cf13821baa0e877e09`

**Push status:** pushed to `origin/research/leakage-free-ser`, verified with `git ls-remote`.

**Next step:** Phase 3: WavLM baseline under the same split and calibration protocol.

---

## Step 3.1 — Frozen WavLM baseline

**Step name:** Phase 3 WavLM Base+ and Large baseline (EXP-003, EXP-003c)

**Owner decisions:** both checkpoints; frozen encoder plus a small head; learned layer weights
(no layer picked by looking at results). On 2026-12-15 the owner asked me to continue through
Phase 5 (and Phase 6 if possible) overnight, and to commit locally and push the next morning.

**Files changed:** `wavlm_ser.py` (new), `tests/test_wavlm_calibration.py` (new, 11 tests),
`research/configs/phase3.json`, `research/phase3_run.py`, `research/phase3_controls.py`,
`research/results/phase3/*`, `research/logs/phase3_*.log`, research docs. The embedding caches
(`data/wavlm_*.npz`, 356 MB and 911 MB) and the model weights (HF cache) are not in the repository.

**Implementation summary:** see `METHODOLOGY.md` §Phase 3. Embeddings were extracted once per
checkpoint from pinned revisions. The head and k-shot calibration run per fold. The runner
asserts that the scored clips are identical to Phase 2.

**Tests executed:** `python -m pytest tests -q`, plus a label-shuffle control on real data.

**Test results:** 46 passed. The shuffle control is at chance (0.231 / 0.248).

**Experimental results:** `RESULTS.md` §Phase 3. Frozen WavLM Large at k = 20 reaches
0.849 ± 0.004 macro-F1 (TGAT+SVM: 0.672). WavLM improves on Phase 2 at every k and in every
protocol. The k = 2 dip persists. Cross-corpus improves strongly.

**Known limitations:** possible pre-training exposure to public acted corpora; untuned head;
single partition; no significance tests yet.

**Commit hash:** `ba07873`

**Push status:** pushed 2026-12-15 to `origin/research/leakage-free-ser`, verified with `git ls-remote`.

**Next step:** Phase 4: WavLM + graph fusion.

---

## Step 4.1 — WavLM + graph fusion

**Files changed:** `wavlm_ser.py` (optional early-fusion branch, bit-identical to Phase 3
without extra features, checked on a saved reference), `tests/test_wavlm_calibration.py`
(+4 tests), `research/configs/phase4.json`, `research/phase4_run.py` (code commit `5d6d4e4`);
`research/results/phase4/*`, `research/logs/phase4_*.log`, research docs (this commit).

**Tests executed:** `python -m pytest tests -q`: 50 passed at the code commit. Every run asserts
that its scored clips are identical to Phase 3.

**Experimental results:** `RESULTS.md` §Phase 4. Negative result: early fusion is level with
WavLM alone, and late fusion is worse in 59 or 60 of 60 cells per system.

**Known limitations:** only one early-fusion architecture; no learned or nested late-fusion
weights (not pre-registered); frozen encoder.

**Commit hash / push status:** `5d6d4e4` (code), `8e0c2c6` (results); pushed 2026-12-15 to `origin/research/leakage-free-ser`, verified with `git ls-remote`.

**Next step:** Phase 5: statistics and ablations.

---

## Step 5.1 — Statistics and ablations

**Files changed:** `calibration.py`, `train_mood.py`, `wavlm_ser.py` (opt-in ablation switches:
mean shrinkage `mean_shrink`, layer mode; all defaults bit-identical, checked against a saved
reference; `wavlm_ser.extract` also gets an `out` path used by Phase 6, plus a fix for a
variable-shadowing bug in that new path), `tests/test_phase5_ablations.py` (new, 6 tests),
`research/configs/phase5.json`, `research/phase5_stats.py`, `research/phase5_ablate.py`,
`research/results/phase5/*`, logs, research docs.

**Tests executed:** `python -m pytest tests -q`: 56 passed. Every ablation run asserts that its
scored clips are identical to Phase 2/3. The stats script's macro-F1 matches sklearn exactly.

**Results:** `RESULTS.md` §Phase 5. All main conclusions are significant at the speaker level
after Holm correction. Fusion gives no significant gain. Mean shrinkage (m0 = 5) removes the
small-k dip.

**Known limitations:** ablations were run on Base+ only, not Large. The permutation p is bounded
at 0.0002 (5000 permutations). Ablations reuse the same folds as the main results, so they are
analyses and not a basis for re-selecting the reported configuration.

**Commit hash / push status:** `249f9e0`; pushed 2026-12-15 to `origin/research/leakage-free-ser`, verified with `git ls-remote`.

**Next step:** Phase 6: multilingual corpora.

---

## Step 6.1 — Multilingual corpora (within-corpus)

**Data:** CaFE, SUBESCO and Emozionalmente from their official Zenodo records (open access, CC
licences, MD5 verified), stored only in the git-ignored `data/multilingual/`. See `PHASE6_DATA.md`.
Corpora that need registration or a licence agreement were not downloaded.

**Files changed:** `multilingual.py` (new: loaders, label mapping, feature/embedding caches),
`tests/test_multilingual.py` (new, 5 tests), `research/configs/phase6.json`,
`research/phase6_run.py`, `research/PHASE6_DATA.md`, `research/results/phase6/*`, logs, docs.

**Tests executed:** `python -m pytest tests -q`: 61 passed. Corpus counts match the
documentation; no file was dropped.

**Incident:** the first WavLM extraction for these corpora crashed when saving, because of a
variable-shadowing bug in the new `out` path of `wavlm_ser.extract`. Nothing was saved; the bug
was fixed (`249f9e0`) and extraction re-run before any result.

**Results:** `RESULTS.md` §Phase 6. The English findings replicate in three more languages.

**Commit hash / push status:** `733eab0`; pushed 2026-12-15 to `origin/research/leakage-free-ser`, verified with `git ls-remote`.

**Next step:** Step 6.2: confirmatory test of mean shrinkage on these corpora; then Phase 7.

---

## Step 6.2 — Confirmatory mean-shrinkage test

**Pre-registration:** `research/configs/phase6.json` § confirmatory_mean_shrinkage, committed as
`bb58810` before any m0 run on these corpora.

**Files changed:** `research/phase6_run.py` (parts `confirm` and `confirm_stats`),
`research/results/phase6/confirm*`, `research/logs/phase6_confirm.log`, docs.

**Results:** `RESULTS.md` §Step 6.2. H1 is confirmed in 5 of 6 tests. H2 holds on CaFE and
SUBESCO by point estimate; on Emozionalmente m0 = 5 still helps at its largest k (10).

**Commit hash / push status:** `bb58810` (pre-registration), `e0936b0` (results); pushed 2026-12-15 to `origin/research/leakage-free-ser`, verified with `git ls-remote`.

**Next step:** Phase 7 (cross-language generalisation). Not started: the owner asked for Phases 3–6
tonight, so the next step is the owner's review.

---

## Step 7.1 — Cross-language evaluation

**Pre-registration:** `research/configs/phase7.json`, commit `1149f13`, before any run.

**Owner decision (2026-12-15):** m0 = 5 is the main setting, with m0 = 0 reported alongside.

**Files changed:** see `CHANGELOG.md` §Phase 7.

**Tests executed:** `python -m pytest tests -q`: 74 passed.

**Incidents:** the first SVM run crashed at startup (worker pickling, fixed in `f64d048`, nothing saved).
The runs were paused twice at the owner's request and resumed; finished settings were skipped, and all
saved records were validated after each pause. Phase 6 speaker count corrected (166, not 181).

**Results:** `RESULTS.md` §Phase 7. The central hypothesis (graphs are more robust across languages) is
**not supported**. WavLM transfers best, and unlabelled speaker calibration helps across languages.

**Commit hash / push status:** `1149f13` (pre-registration), `f64d048`, `6e97406` (results); pushed 2026-12-16, verified with `git ls-remote`.

**Next step:** Phase 8 needs IEMOCAP or MSP-Podcast, which the owner must request; then Phase 9.

---

## Step 8.1 — Access check for natural speech

IEMOCAP and MSP-Podcast are not available on this machine and need an agreement only the owner can make.
No experiment was run. Protocol for later use: `PHASE8_ACCESS.md`.

---

## Step 9.1 — Chatbot validation

**Files changed:** see `CHANGELOG.md` §Phases 8 and 9.

**Tests executed:** `python -m pytest tests -q`: 127 passed. Five of the new tests failed first and confirmed real defects.

**Results:** `PHASE9_CHATBOT.md`.

**Known limitations:** no user study; distress rules are English keyword patterns tested on the prompts that led to
them; the first language-model run was stopped by a time limit before saving and was rerun.

**Commit hash / push status:** `5782a8f`; push waiting for the owner's GitHub sign-in on 2026-12-16

**Next step:** Phase 10.

---

## Step 10.1 — Manuscript draft

**Files:** `paper/manuscript.md`, `paper/make_figures.py`, `paper/figures/`, `paper/JOURNALS.md`.

**Checks:** every cell of Tables 1–3 was compared with the result records (no mismatch). All 21 references are
cited, and their details were checked on Crossref or arXiv. Most were read at abstract level only.

**Known limitations:** acted speech only (Phase 8 blocked); English statistics family was committed together with
its results; author details, declarations and journal template are missing.

**Next step:** owner review.

## Owner actions pending

1. Apply for IEMOCAP and/or MSP-Podcast access if Phase 8 is wanted (licence terms must be accepted by the owner).
2. Review `paper/manuscript.md`, complete the author details and choose a journal (`paper/JOURNALS.md`).
3. Have the chatbot's distress rules reviewed by someone qualified before vulnerable people use it.
