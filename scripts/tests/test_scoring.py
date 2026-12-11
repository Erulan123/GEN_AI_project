"""tests the scoring of 06 on a made-up melody where we know the right answer"""

import csv
import json

import numpy as np
import pretty_midi
import pytest

MELODY = np.array([
    [0.50, 0.90, 64],
    [1.00, 1.40, 62],
    [1.50, 2.20, 60],
    [2.30, 2.70, 62],
    [2.80, 3.60, 64],
])


def changed(onset=0.0, pitch=0, longer=1.0):
    notes = MELODY.copy()
    notes[:, :2] += onset
    notes[:, 2] += pitch
    notes[:, 1] = notes[:, 0] + longer * (notes[:, 1] - notes[:, 0])
    return notes


@pytest.mark.parametrize("prediction, expected", [
    (MELODY, {"COn": 1, "COnP": 1, "COnPOff": 1}),
    (changed(onset=0.06), {"COn": 0, "COnP": 0, "COnPOff": 0}),
    (changed(pitch=1), {"COn": 1, "COnP": 0, "COnPOff": 0}),
    (changed(longer=1.5), {"COn": 1, "COnP": 1, "COnPOff": 0}),
    (np.zeros((0, 3)), {"COn": 0, "COnP": 0, "COnPOff": 0}),
], ids=["same", "late", "transposed", "longer", "empty"])
def test_scores(scoring, prediction, expected):
    scores = scoring.score(MELODY, prediction)
    for metric, target in expected.items():
        assert scores[metric][2] == pytest.approx(target, abs=0.01), metric


def errors(scoring, reference, prediction):
    counts = scoring.count_errors(np.array(reference, dtype=float).reshape(-1, 3),
                                  np.array(prediction, dtype=float).reshape(-1, 3))
    return {name: count for name, count in counts.items() if count}


def test_errors_octave(scoring):
    assert errors(scoring, MELODY, changed(pitch=12)) == {"octave_error": 5}


def test_errors_late_onset(scoring):
    assert errors(scoring, MELODY, changed(onset=0.06)) == {"onset_off": 5}


def test_errors_wrong_pitch_and_late(scoring):
    assert errors(scoring, [[0, 1, 60]], [[0.1, 1, 62]]) == {"wrong_pitch": 1, "onset_off": 1}


def test_errors_merged(scoring):
    assert errors(scoring, [[0, 1, 60], [1, 2, 62]], [[0, 2, 60]]) == {"merged": 2}


def test_errors_split(scoring):
    assert errors(scoring, [[0, 1, 60]], [[0, 0.5, 60], [0.5, 1, 60]]) == {"split": 1}


def test_errors_missed_and_extra(scoring):
    assert errors(scoring, [[0, 1, 60], [2, 3, 62]], [[0, 1, 60], [5, 6, 60]]) == \
        {"correct": 1, "missed": 1, "extra": 1}


def test_errors_empty_reference(scoring):
    assert errors(scoring, [], [[0, 1, 60]]) == {"extra": 1}


def test_best_shift_finds_offset(scoring):
    assert scoring.best_shift(MELODY, changed(onset=-0.25)) == pytest.approx(0.25, abs=0.011)


def test_best_shift_empty_prediction(scoring):
    assert scoring.best_shift(MELODY, np.zeros((0, 3))) == 0.0


def same_notes(notes):
    return notes.shape == MELODY.shape and np.allclose(notes, MELODY, atol=0.002)


def test_read_model_midi_keeps_singing_only(scoring, tmp_path):
    midi = pretty_midi.PrettyMIDI()
    voice, piano = pretty_midi.Instrument(program=65), pretty_midi.Instrument(program=0)
    for onset, offset, pitch in MELODY:
        voice.notes.append(pretty_midi.Note(100, int(pitch), onset, offset))
        piano.notes.append(pretty_midi.Note(100, int(pitch) - 12, onset, offset))
    midi.instruments += [voice, piano]
    midi.write(str(tmp_path / "model.mid"))
    assert same_notes(scoring.read_prediction(tmp_path / "model.mid"))


def test_read_csd_csv(labels, tmp_path):
    with open(tmp_path / "csd.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["start", "end", "pitch", "syllable"])
        writer.writerows([[on, off, int(p), "la"] for on, off, p in MELODY])
    assert same_notes(labels.read_labels(tmp_path / "csd.csv", "csd"))


def test_read_n20emv2_json(labels, tmp_path):
    (tmp_path / "annotations.json").write_text(json.dumps({"1.1.a-1": {"split": "test", "midi": MELODY.tolist()}}))
    assert same_notes(labels.read_labels(tmp_path / "annotations.json", "1.1.a-1"))


def test_saved_labels_read_back(labels, tmp_path):
    import importlib
    common = importlib.import_module("00_common")
    labels.save_notes(MELODY, tmp_path / "labels.csv")
    assert same_notes(common.read_notes(tmp_path / "labels.csv"))


def test_note_list_prediction_keeps_decimals(scoring, labels, tmp_path):
    labels.save_notes(changed(pitch=0.3), tmp_path / "system.csv")
    prediction = scoring.read_prediction(tmp_path / "system.csv")
    assert np.allclose(prediction[:, 2], MELODY[:, 2] + 0.3)
    assert scoring.score(MELODY, prediction)["COnP"][2] == pytest.approx(1.0)


def test_edits_perfect_is_zero(scoring):
    assert scoring.count_edits(MELODY, MELODY) == (0, 0)


def test_edits_one_per_simple_error(scoring):
    assert scoring.count_edits(MELODY, changed(pitch=1)) == (5, 0)
    assert scoring.count_edits(MELODY, changed(onset=0.06)) == (5, 0)
    assert scoring.count_edits([[0, 1, 60]], [[0.1, 1, 62]]) == (2, 0)


def test_edits_split_counts_each_piece(scoring):
    reference = np.array([[0, 1, 60.0]])
    assert scoring.count_edits(reference, np.array([[0, 0.3, 60], [0.3, 0.6, 60], [0.6, 1, 60.0]])) == (3, 0)


def test_edits_missed_extra_and_lengths(scoring):
    reference = np.array([[0, 1, 60.0], [2, 3, 62.0]])
    prediction = np.array([[0, 1.5, 60.0], [5, 6, 60.0]])
    assert scoring.count_edits(reference, prediction) == (2, 1)
