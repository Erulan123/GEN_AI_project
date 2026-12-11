"""checks that every downloaded dataset has the expected number of recordings in each split"""

from collections import Counter

import pytest

pytestmark = pytest.mark.data


@pytest.fixture(scope="module")
def splits():
    import importlib
    return importlib.import_module("00_common").load_script("03")


def test_split_counts(splits):
    checked = 0
    for name, (make_rows, expected) in splits.DATASETS.items():
        rows = make_rows()
        if not rows:
            continue
        assert dict(Counter(row["split"] for row in rows)) == expected, name
        checked += 1
    assert checked >= 2


def test_no_recording_in_two_splits(splits):
    for name, (make_rows, _) in splits.DATASETS.items():
        ids = [row["id"] for row in make_rows()]
        assert len(ids) == len(set(ids)), name


def test_both_keys_of_a_csd_song_in_the_same_split(splits):
    split_of = {}
    for row in splits.csd_rows():
        split_of.setdefault((row["language"], row["song"]), set()).add(row["split"])
    assert all(len(found) == 1 for found in split_of.values())
