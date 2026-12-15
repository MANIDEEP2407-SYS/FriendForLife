# Phase 8 — Naturalistic speech: access check (2026-12-16)

**Status: not done. No Phase 8 experiment was run and no result is claimed.** Neither corpus is on
this machine, and both need an agreement that only the project owner (or their institution) can make.

| | IEMOCAP | MSP-Podcast |
|---|---|---|
| Access | Electronic release form at [USC SAIL](https://sail.usc.edu/iemocap/iemocap_release.htm), from an academic e-mail address; requests are checked by hand (3–5 days) | Free academic licence; a data transfer form must be signed by someone with signing authority for the institution ([MSP lab page](https://lab-msp.com/MSP/MSP-Podcast.html)) |
| Commercial use | Not shared for commercial purposes | Licence described as academic; commercial terms not clear from the page |
| Speech | Acted, scripted and improvised dialogues in a studio | Spontaneous speech from podcasts |
| Speakers / size | 10 actors (5 female, 5 male), about 12 hours | v2.0: 264,705 speaking turns, 409 hours; 2,220 speakers in the training partition |
| Labels | Categorical and dimensional, several annotators | Categorical (anger, happiness, sadness, disgust, surprise, fear, contempt, neutral, other) and activation / dominance / valence, crowdsourced and student annotators |
| Official splits | None stated on the pages seen | Train, development, test 1–3; test 3 labels are hidden |
| Reference | Busso et al., *Language Resources and Evaluation* 42(4), 2008, doi:10.1007/s10579-008-9076-6 | Busso et al., "The MSP-Podcast corpus", arXiv:2509.09791 |

How this was checked: the MSP-Podcast page was read directly. The IEMOCAP pages could not be opened by
the automated reader (certificate error), so those facts come from search-engine extracts of the same
pages and should be confirmed in a browser before applying.

## Differences that matter for this project

- Our labels are the **intended** emotion of an actor. These corpora are labelled by what annotators
  **perceived**, with disagreement. Scores are therefore not comparable with Phases 2–7.
- IEMOCAP is improvised but still performed by actors. Only MSP-Podcast is natural speech.
- Class balance is natural rather than designed, and segments differ in length and channel.

## Protocol to use if access is granted (fixed now, before seeing any data)

1. Same mood mapping as `mood_graph.RAVDESS_TO_MOOD`; IEMOCAP "excited" → happy; frustration, contempt,
   "other" and no-agreement segments are excluded and counted.
2. Zero-shot transfer: the models and hyperparameters of Phase 7, trained on the five acted corpora.
3. Within-corpus: IEMOCAP leave-one-session-out; MSP-Podcast official train / development / test 1.
4. Unlabelled speaker calibration with k ∈ {0, 2, 5, 10, 20}, m0 ∈ {0, 5}, only for segments with a known speaker.
5. Same systems, macro-F1 and UAR, speaker bootstrap, Holm correction. Reported separately from acted corpora.
