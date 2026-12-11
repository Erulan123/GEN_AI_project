"""tests the helpers in 00_common.py"""

import importlib

import numpy as np

common = importlib.import_module("00_common")


def test_test_set_names_parse():
    for name in common.TEST_SETS:
        dataset, split = common.split_test_set(name)
        assert dataset and split and "_" not in dataset


def test_csv_round_trip(tmp_path):
    rows = [{"id": "a", "split": "test"}, {"id": "b", "split": "train"}]
    common.write_csv(tmp_path / "x.csv", rows)
    assert common.read_csv(tmp_path / "x.csv") == rows


def test_read_split(tmp_path, monkeypatch):
    common.write_csv(tmp_path / "toy.csv", [{"id": "a", "split": "test"}, {"id": "b", "split": "train"},
                                            {"id": "c", "split": "test"}])
    monkeypatch.setattr(common, "SPLITS", tmp_path)
    assert [row["id"] for row in common.read_split("toy_test")] == ["a", "c"]


def test_read_notes_cleans_and_sorts(tmp_path):
    common.write_csv(tmp_path / "labels.csv", [
        {"onset_s": 1.0, "offset_s": 1.5, "midi_pitch": 62},
        {"onset_s": 0.5, "offset_s": 0.5, "midi_pitch": 60},
        {"onset_s": 0.0, "offset_s": 0.4, "midi_pitch": 64},
    ])
    assert np.array_equal(common.read_notes(tmp_path / "labels.csv"), [[0.0, 0.4, 64], [1.0, 1.5, 62]])


def test_average_and_recording_rows(tmp_path):
    rows = [{"song": "a", "COnP_F1": 0.5}, {"song": "b", "COnP_F1": 0.7}, {"song": "AVERAGE / TOTAL", "COnP_F1": 0.6}]
    common.write_csv(tmp_path / "scores.csv", rows)
    assert common.average_row(tmp_path / "scores.csv")["song"] == "AVERAGE / TOTAL"
    assert [row["song"] for row in common.recording_rows(tmp_path / "scores.csv")] == ["a", "b"]
