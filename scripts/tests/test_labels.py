"""tests the label readers of 04 (TONAS tuning, Opencpop phonemes and the problem checks)"""

import numpy as np
import pytest


def test_tonas_tuning_is_removed(labels, tmp_path):
    path = tmp_path / "01-D_Test.notes.Corrected"
    path.write_text("43\n0.50, 0.40, 66.43, 0.1\n1.00, 0.25, 64.43, 0.2\n")
    assert labels.read_tonas_notes(path) == [[0.5, 0.9, 66.0], [1.0, 1.25, 64.0]]


def opencpop_line(phonemes, notes, note_lengths, phoneme_lengths, slurs):
    return "|".join(["2001000001", "x", phonemes, notes, note_lengths, phoneme_lengths, slurs])


def test_opencpop_phonemes_joined_into_notes(labels, tmp_path):
    line = opencpop_line(
        phonemes="g an SP a a l a l a",
        notes="C4 C4 rest D4 E4 C4 C4 C4 C4",
        note_lengths="0.5 0.5 0.2 0.3 0.3 0.4 0.4 0.4 0.4",
        phoneme_lengths="0.1 0.4 0.2 0.3 0.3 0.1 0.3 0.1 0.3",
        slurs="0 0 0 0 1 0 0 0 0",
    )
    path = tmp_path / "transcriptions.txt"
    path.write_text(line + "\n", encoding="utf-8")
    notes = labels.read_opencpop(path, "2001000001")
    expected = [
        [0.1, 0.5, 60],
        [0.7, 1.0, 62],
        [1.0, 1.3, 64],
        [1.4, 1.7, 60],
        [1.8, 2.1, 60],
    ]
    assert np.allclose(notes, expected, atol=1e-6)


def test_check_flags_problems(labels):
    notes = np.array([
        [0.0, 0.0, 60],
        [0.5, 1.2, 60],
        [1.0, 1.5, 90],
        [9.0, 12.0, 62],
    ], dtype=float)
    cleaned, problems = labels.check("song", notes, audio_seconds=10.0)
    assert len(cleaned) == 3
    text = "; ".join(problems)
    for expected in ("no length", "overlap", "outside MIDI", "audio is 10.0 s"):
        assert expected in text


def test_check_known_problem_and_clean_recording(labels):
    clean = np.array([[0.0, 0.5, 60], [0.6, 1.0, 62]], dtype=float)
    assert labels.check("song", clean, audio_seconds=2.0)[1] == []
    assert "late" in labels.check("kr039a", clean, audio_seconds=2.0)[1][0]


@pytest.mark.parametrize("suffix", [".txt", ".mid"])
def test_unknown_label_format(labels, tmp_path, suffix):
    with pytest.raises(ValueError):
        labels.read_labels(tmp_path / f"labels{suffix}", "x")


def test_ismir2014_keeps_pitch_decimals(labels, tmp_path):
    path = tmp_path / "child1.GroundTruth.txt"
    path.write_text("0.622 0.843 59.17\n1.010 1.315 60.87\n\n")
    assert labels.read_labels(path, "child1").tolist() == [[0.622, 0.843, 59.17], [1.01, 1.315, 60.87]]
