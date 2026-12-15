"""
Leakage-free k-shot speaker calibration.

Replaces the transductive per-speaker z-scoring (statistics from *all* of a test speaker's
clips) used in the original `personalise()` functions.

Protocol (see research/METHODOLOGY.md):
  * For every speaker a fixed, seeded calibration POOL is set aside once
    (Protocol A: up to `pool_size` clips chosen at random, without labels;
     Protocol B: that speaker's neutral clips, in seeded random order).
  * k-shot calibration uses the first k clips of the pool. Because all k are drawn from the
    same pool, every k (including k = 0) is evaluated on the SAME clips: the speaker's clips
    outside the pool. Pool clips are never scored.
  * Statistics for a speaker come only from its k calibration clips. Training speakers are
    normalised the same way (matched k-shot), so train and test see equally noisy statistics.
  * Optional variance shrinkage pulls the k-clip variance towards a prior within-speaker
    variance estimated on TRAINING speakers only.

Nothing in this module reads emotion labels. Protocol B needs a per-clip `neutral` flag,
which is the documented deployment assumption (the user can record neutral speech at enrolment).
"""

from dataclasses import dataclass, field

import numpy as np

PROTOCOLS = ("A", "B")
EPS = 1e-6


@dataclass
class CalibrationPlan:
    """Per-speaker calibration pools. pools[speaker] = ordered clip indices (first k = k-shot)."""
    protocol: str
    seed: int
    pool_size: int
    pools: dict = field(default_factory=dict)

    def calibration(self, speaker, k):
        """Indices of the k calibration clips of `speaker`, or None if the pool is too small."""
        pool = self.pools.get(speaker, np.array([], int))
        if k == 0:
            return np.array([], int)
        return pool[:k] if len(pool) >= k else None

    def pool_indices(self):
        return np.concatenate([p for p in self.pools.values()]) if self.pools else np.array([], int)

    def eval_indices(self, idx):
        """Clips in `idx` that are not in any calibration pool (the common evaluation set)."""
        return np.setdiff1d(np.asarray(idx), self.pool_indices())

    def feasible_speakers(self, k):
        return [s for s, p in self.pools.items() if len(p) >= k]

    def metadata(self, k=None):
        """JSON-serialisable record of what was used for calibration."""
        out = {"protocol": self.protocol, "seed": self.seed, "pool_size": self.pool_size,
               "pools": {str(s): [int(i) for i in p] for s, p in self.pools.items()}}
        if k is not None:
            out["k"] = k
            out["insufficient_speakers"] = [str(s) for s, p in self.pools.items() if len(p) < k]
        return out


def make_plan(groups, speakers=None, pool_size=20, protocol="A", seed=0, neutral=None):
    """Draw a calibration pool for each speaker in `speakers` (default: all).

    Protocol A: a random subset of `pool_size` clips (label-independent).
    Protocol B: up to `pool_size` of the speaker's neutral clips (`neutral` bool mask required).
    The draw for a speaker depends only on (seed, speaker id, that speaker's clip indices),
    so adding or removing other speakers never changes it.
    """
    if protocol not in PROTOCOLS:
        raise ValueError(f"protocol must be one of {PROTOCOLS}")
    if protocol == "B" and neutral is None:
        raise ValueError("Protocol B needs a neutral mask")
    groups = np.asarray(groups)
    speakers = np.unique(groups) if speakers is None else np.unique(speakers)
    plan = CalibrationPlan(protocol, seed, pool_size)
    for s in speakers:
        idx = np.where(groups == s)[0]
        if protocol == "B":
            idx = idx[np.asarray(neutral)[idx]]
        rng = np.random.default_rng([seed, _speaker_key(s)])
        plan.pools[s] = rng.permutation(idx)[:pool_size]
    return plan


def _speaker_key(s):
    """Stable non-negative integer for a speaker id (ints or strings)."""
    if isinstance(s, (int, np.integer)):
        return int(s) & 0x7FFFFFFF
    return sum((i + 1) * ord(c) for i, c in enumerate(str(s))) & 0x7FFFFFFF


# ---------- statistics ----------

def prior_variance(rows_by_speaker):
    """Mean within-speaker variance over (training) speakers. rows_by_speaker: list of 2-D arrays."""
    v = [np.var(r, axis=0) for r in rows_by_speaker if len(r) > 1]
    return np.mean(v, axis=0) if v else None


def fit_stats(rows, prior_var=None, shrink=0.0, prior_mean=None, mean_shrink=0.0):
    """Mean and std from calibration rows only.

    rows: (n, d). With shrink = n0 > 0 and a prior variance, the variance is
    (n * s^2 + n0 * prior) / (n + n0). Constant / near-constant features get std 1
    (centring only), so there is never a division by ~0. NaNs are ignored.
    """
    rows = np.asarray(rows, dtype=np.float64)
    if rows.ndim != 2 or len(rows) == 0:
        raise ValueError("fit_stats needs at least one calibration row")
    mu = np.nanmean(rows, axis=0)
    var = np.nanvar(rows, axis=0)
    n = len(rows)
    if prior_var is not None and shrink > 0:
        var = (n * var + shrink * prior_var) / (n + shrink)
    if prior_mean is not None and mean_shrink > 0:          # Phase 5 ablation (default off)
        mu = (n * mu + mean_shrink * prior_mean) / (n + mean_shrink)
    sd = np.sqrt(var)
    sd = np.where(np.isfinite(sd) & (sd > EPS), sd, 1.0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    return mu, sd


def apply_stats(x, mu, sd):
    return (x - mu) / sd


# ---------- normalising a whole set of speakers ----------

def train_calibration(groups, train_idx, k, protocol, seed, neutral=None):
    """Matched k-shot calibration clips for TRAINING speakers (fresh draw per speaker).

    Returns {speaker: indices}. Speakers with fewer than k eligible clips use all eligible clips
    (or, under Protocol B with no neutral clip, are returned with an empty array and left
    un-normalised by the caller's `fallback`)."""
    plan = make_plan(groups, speakers=np.unique(np.asarray(groups)[train_idx]),
                     pool_size=max(k, 1), protocol=protocol, seed=seed + 7919, neutral=neutral)
    return {s: p[:k] for s, p in plan.pools.items()}


def normalise(rows_of, apply_clip, cal_by_speaker, groups, prior_var=None, shrink=0.0,
              prior_mean=None, mean_shrink=0.0):
    """Generic driver. For every speaker in cal_by_speaker, fit stats on rows_of(cal clips) and
    apply them to all of that speaker's clips via apply_clip(clip_idx, mu, sd).

    rows_of(indices) -> 2-D rows used for statistics (e.g. utterance vectors or window vectors).
    Returns {speaker: (mu, sd)}; speakers with an empty calibration set are skipped.
    """
    groups = np.asarray(groups)
    stats = {}
    for s, cal in cal_by_speaker.items():
        if cal is None or len(cal) == 0:
            continue
        mu, sd = fit_stats(rows_of(cal), prior_var, shrink, prior_mean, mean_shrink)
        stats[s] = (mu, sd)
        for i in np.where(groups == s)[0]:
            apply_clip(i, mu, sd)
    return stats


def neutral_mask_from_paths(paths):
    """True for clips whose ORIGINAL corpus label is neutral (RAVDESS code 01, CREMA-D NEU).

    RAVDESS 'calm' (02) is deliberately not neutral (decision recorded in RESEARCH_LOG.md)."""
    import os
    out = []
    for p in paths:
        b = os.path.basename(str(p))[:-4]
        if "-" in b:                      # RAVDESS mm-vc-EE-ii-ss-rr-aa
            out.append(b.split("-")[2] == "01")
        else:                             # CREMA-D actor_sentence_EMO_level
            out.append(b.split("_")[2] == "NEU")
    return np.array(out, bool)
