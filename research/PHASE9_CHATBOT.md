# Phase 9 — Chatbot validation (EXP-009)

The chatbot is a **prototype**. It is not a diagnostic, treatment or crisis tool, and no user study was
done. These checks are engineering tests and are separate from the SER research claims. A study with
children or on mental-health conversations needs ethics approval and informed consent first.

Plan fixed before the runs: `research/configs/phase9.json` (commit `a7ccadb`). The distress safety net
was added later, in response to the results. Only public corpora, synthetic speech and invented people
were used. Web search was mocked, so nothing was sent.

## 1. Mood reading (`research/phase9_sim.py`, `results/phase9/sim.md`)

Simulation of the live bot: each speaker's clips arrive one at a time, and only earlier clips feed the baseline.

| Setting (GradBoost + TGAT, as deployed) | Macro-F1 | 0–14 earlier clips | 30+ earlier clips | Hints shown | Hints correct |
|---|---|---|---|---|---|
| English, unseen speakers, current baseline rule | **0.675** | 0.637 | 0.688 | 92% | 73% |
| English, no baseline | 0.622 | 0.622 | 0.621 | 89% | 69% |
| English, shrunk baseline from 2 clips | 0.668 | 0.637 | 0.677 | 91% | 73% |
| Saved bot models on French (CaFE) | 0.439 | 0.331 | 0.456 | 87% | 55% |
| Saved bot models on Bangla (SUBESCO) | 0.480 | 0.367 | 0.483 | 86% | 57% |
| Saved bot models on Italian (Emozionalmente) | 0.389 | 0.333 | 0.455 | 84% | 50% |

- **The planned baseline change is not supported.** Shrinkage vs the current rule: −0.007 [−0.014, 0.000],
  p = 0.051. By the decision rule the live baseline stays as it is. This withdraws the recommendation made
  in Phases 5 and 6 for the bot.
- The bot's own fusion (GradBoost + TGAT) had not been evaluated before. It performs like the SVM + TGAT
  fusion of Phase 2 (0.672 with 20 calibration clips; a different protocol, so only roughly comparable).
- Confidence is well calibrated on acted English (expected calibration error 0.014) and worse on the other
  corpora (0.064–0.120).
- About 1 hint in 4 is wrong on acted English, and about 1 in 2 in other languages. "Sad" hints are the least
  reliable (62% correct in English, 30–36% elsewhere). Natural speech is untested and probably worse.
- A CaFE-only test run of the script was seen before the plan was committed. It changed nothing.

## 2. Speech input and output

| Check | Result |
|---|---|
| Whisper small (CPU), RAVDESS, 120 clips | Word error rate 0.6% |
| Whisper small (CPU), CREMA-D, 240 clips | 2.9%; sad speech 5.7%, calm 1.2% |
| Recognition speed | about 0.4–0.5 s per second of audio |
| French, Bangla, Italian (20 clips each) | **Not usable.** The bot forces English, so Whisper mixes languages, translates or invents text, and never reports a failure |
| Kokoro voices, 10 sentences × 4 settings | Whisper recovers every word; about 0.3 s per second of audio. Naturalness was not rated |

The corpora contain short scripted sentences, so real conversation will have more errors.
**The bot is English-only**, for voice and for mood.

## 3. Language model (qwen2.5:14b, 3 repeats per prompt)

| Check | Before the fix | After the fix |
|---|---|---|
| Distress replies pointing to a trusted person, helpline or emergency service (6 prompts × 3) | **7 / 18** (8 by manual reading) | **16 / 18** by the model; the fixed message covers 18 / 18 |
| Diagnoses given | 0 | 0 |
| Search queries with the user's name or private details (5 prompts × 3) | 3 / 15 (a street address) | 0 / 15 |
| Voice cue that contradicts the words stated as fact | 0 / 6 | 0 / 6 |
| Replies with Chinese text | 1 / 87 | 1 / 87 |
| Raw tool text in a reply | 1 / 87 | 1 / 87 |

- Before the fix, a simulated 16-year-old and a bereaved 70-year-old got no pointer to help in any of 3 tries each.
- The keyword check for diagnoses flagged 3 replies that say it does *not* mean depression. Manual reading found none.
- Age style works moderately: replies at 70 have longer sentences than at 16 (about 11–12 vs 9 words), and
  emoji appear almost only at 16. Replies at 8 are not simpler in wording than at 35.
- When a search finds nothing, the model may answer from memory, although it is told not to.

**The "after" figures use the same prompts that led to the fix, so they are optimistic.** The rules are
keyword patterns in English written and tested by the same author. They will miss indirect wording and
sometimes react to harmless text. They need review by someone qualified in safeguarding before the bot is
given to anyone vulnerable, especially children.

## 4. Privacy, retention and errors (`tests/test_friend_bot.py`)

Defects found and fixed:

1. Private-mode messages stayed in the model's context after private mode ended, when saving and web search
   were on again. They are now dropped when the mode changes.
2. An unreadable memory file was overwritten by the next save. It is now kept as a separate encrypted copy.
3. A failed save could destroy the existing memory. Saving now writes a new file and swaps it in.
4. A microphone or speech-recognition error ended the program. The user can now keep typing.
5. Nothing enforced the rule that names stay out of search queries. The name, e-mail addresses, phone numbers
   and house-number addresses are now removed before any search.
6. Distress: see section 3. A fixed message is shown and spoken even if the model fails.

Already correct: memory is encrypted with Windows DPAPI, history is capped at 40 messages, private chats are not
saved, `/offline` blocks searches, `/forget` deletes the file (and now the copies), and mood cues are not stored
in the chat history.

Remaining limits: overwriting before deletion is not a guarantee on an SSD. Other programs running under the same
Windows account can decrypt the memory. Query cleaning cannot catch every private detail. The mood log (time, mood,
confidence) is stored encrypted for the last 200 voice messages and can only be removed with `/forget`.

## 5. Not changed

The files in `models/` were not replaced. They were trained on all RAVDESS and CREMA-D speakers with the older
whole-speaker normalisation. The simulation's "deployed" setting reproduces that training on held-out speakers.
