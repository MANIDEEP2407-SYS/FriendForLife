# Research log

Branch: `research/leakage-free-ser`. Remote: `origin` (GitHub `FriendForLife`).

## Phase checklist

| Phase | Not started | In progress | Impl. complete | Tests passed | Results verified | Docs complete | Commit | Push verified |
|---|---|---|---|---|---|---|---|---|
| 0 Audit & baseline reproduction | | | [x] | n/a (no code under test) | [x] | [x] | [x] `62e2eef` | [x] |
| 1 Leakage-free calibration | [x] | | | | | | | |
| 2 Leak-free reproduction | [x] | | | | | | | |
| 3 WavLM baseline | [x] | | | | | | | |
| 4 WavLM + graph fusion | [x] | | | | | | | |
| 5 Ablations & statistics | [x] | | | | | | | |
| 6 Multilingual datasets | [x] | | | | | | | |
| 7 Cross-language generalisation | [x] | | | | | | | |
| 8 Naturalistic validation | [x] | | | | | | | |
| 9 Chatbot validation | [x] | | | | | | | |
| 10 Manuscript | [x] | | | | | | | |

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

## Open decisions for Phase 1 (need the project owner's choice)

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
