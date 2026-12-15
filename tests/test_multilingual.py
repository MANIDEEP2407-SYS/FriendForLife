"""Phase 6 loader tests (label mapping, speaker ids). Skips if the corpora are not downloaded."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import multilingual as ml  # noqa: E402


def test_mood_mapping_matches_ravdess_convention():
    import mood_graph as mg
    rav = {mg.RAVDESS_NAMES[k]: v for k, v in mg.RAVDESS_TO_MOOD.items()}
    assert ml.MOOD["neutral"] == rav["neutral"] == 0
    assert ml.MOOD["joy"] == rav["happy"] == ml.MOOD["surprise"] == rav["surprised"] == 1
    assert ml.MOOD["sadness"] == rav["sad"] == 2
    assert ml.MOOD["anger"] == ml.MOOD["fear"] == ml.MOOD["disgust"] == rav["angry"] == 3


def test_speaker_id_offsets_do_not_clash():
    import train_mood as tm
    used = set(np.unique(tm.load_features()["actor"])) if os.path.exists(tm.CACHE) else set(range(1, 1100))
    for name, off in ml.OFFSET.items():
        ids = set(range(off, off + 500))
        assert not ids & used
        for other, o2 in ml.OFFSET.items():
            if other != name:
                assert not ids & set(range(o2, o2 + 500))


@pytest.mark.parametrize("name,n,spk", [("cafe", 936, 12), ("subesco", 7000, 20), ("emozionalmente", 6902, 431)])
def test_corpus_counts(name, n, spk):
    if not os.path.exists(ml.feature_path(name)):
        pytest.skip("corpus not downloaded")
    d = ml.load(name)
    assert len(d["mood"]) == n and len(np.unique(d["actor"])) == spk
    assert set(np.unique(d["mood"])) == {0, 1, 2, 3}
    # speaker ids map one-to-one onto the corpus speaker labels, in the cached clip order
    recs = ml.list_recordings(name)
    assert [r[0] for r in recs] == list(d["paths"])
    pairs = set(zip([r[2] for r in recs], d["actor"].tolist()))
    assert len(pairs) == spk == len({a for a, _ in pairs}) == len({b for _, b in pairs})
    assert [ml.MOOD[r[1]] for r in recs] == d["mood"].tolist()
