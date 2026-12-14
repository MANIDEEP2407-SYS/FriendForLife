# Phase 6 data provenance

All three corpora were downloaded on 2026-12-15 from their **official Zenodo records** (open
access, no registration, no terms to accept beyond the Creative Commons licence). Each archive
was verified against the MD5 checksum published by Zenodo. Audio is stored only in the
git-ignored `data/multilingual/` and is **never committed**.

| Corpus | Language | Zenodo record | File used | Size | MD5 (verified) | Licence |
|---|---|---|---|---|---|---|
| CaFE (Lahaie, Lefebvre & Gournay, MMSys 2018) | Canadian French | [1478765](https://zenodo.org/records/1478765) (v1.1) | `CaFE_48k.zip` | 187.2 MB | `5153e8093056174d41bc0afbb4c11d64` | CC BY-NC-SA 4.0 |
| SUBESCO (Sultana et al., PLoS ONE 2021) | Bangla | [4526477](https://zenodo.org/records/4526477) (v1.1) | `SUBESCO.zip` | 1664.5 MB | `13d702cf944bf54d70d66bffc036ed7a` | CC BY 4.0 |
| Emozionalmente (Catania et al., IEEE/ACM TASLP 2025) | Italian | [12616095](https://zenodo.org/records/12616095) (v1.1) | `emozionalmente.zip` | 558.9 MB | `398c6502dd2b0e1e810f927c12897547` | CC BY 4.0 |

The licence fields were read from the Zenodo API records. CaFE's licence also appears in its
`Readme.txt`. CaFE is non-commercial and share-alike, so it may be used for this research, but
a commercial product trained on it would need permission from the Université de Sherbrooke.

## Contents (as loaded by `multilingual.py`)

| Corpus | Clips | Speakers | Emotions (clips each) | Notes |
|---|---|---|---|---|
| CaFE | 936 | 12 actors (6 F, 6 M) | anger, disgust, joy, fear, surprise, sadness: 144 each (2 intensities); neutral: 72 | 6 fixed sentences; 48 kHz → resampled to 16 kHz |
| SUBESCO | 7000 | 20 actors (10 F, 10 M) | 7 emotions × 1000 | 10 sentences × 5 repetitions per emotion and speaker |
| Emozionalmente | 6902 | 431 amateur actors | 7 emotions × 986 | 18 sentences; crowd-sourced, non-professional equipment; 1–105 clips per speaker (median 8) |

These counts match each corpus's documentation. Feature extraction dropped no files.

## Label mapping (fixed a priori, identical to the RAVDESS mapping used since Phase 0)

neutral → calm; joy/happiness and surprise → happy/excited; sadness → sad/down;
anger, fear and disgust → stressed/upset.

Caveat: "calm" is only neutral speech in these corpora (RAVDESS also has an acted "calm"
emotion), and "surprise" → happy follows the existing RAVDESS convention, which is debatable.

## Requested but not used

Corpora that need registration, a signed licence agreement or terms acceptance were **not**
downloaded (for example IEMOCAP, MSP-Podcast and ESD). They need the owner's own application.
EmoDB's licence could not be confirmed from its official page during this session, so it was
not used.
