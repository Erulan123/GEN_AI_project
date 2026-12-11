"""tests the post-processing rules of 12 on made-up singing where we know where the notes start"""

import importlib

import numpy as np
import pytest

pytest.importorskip("librosa")
soundfile = pytest.importorskip("soundfile")

SAMPLE_RATE = 22050


@pytest.fixture(scope="module")
def post():
    return importlib.import_module("00_common").load_script("12")


def sing(segments, length):
    """segments: (start, end, midi pitch) with a soft attack, so each one is a new sung note"""
    time = np.arange(int(length * SAMPLE_RATE)) / SAMPLE_RATE
    sound = np.zeros_like(time)
    for start, end, pitch in segments:
        inside = (time >= start) & (time < end)
        t = time[inside] - start
        f0 = 440 * 2 ** ((pitch + 0.2 * np.sin(2 * np.pi * 5.5 * t) - 69) / 12)
        phase = 2 * np.pi * np.cumsum(f0) / SAMPLE_RATE
        voice = sum(np.sin(h * phase) / h for h in range(1, 10))
        fade = np.minimum(1, np.minimum(t / 0.02, (end - start - t) / 0.03))
        sound[inside] = 0.3 * voice / np.abs(voice).max() * fade
    return sound


def features_of(post, tmp_path, segments, length):
    path = tmp_path / "song.wav"
    soundfile.write(path, sing(segments, length), SAMPLE_RATE)
    return post.compute_features(path)


def test_pitch_change_splits_merged_note(post, tmp_path):
    features = features_of(post, tmp_path, [(0.5, 1.0, 60), (1.0, 1.5, 64)], 2.0)
    settings = post.Settings(split=True, snap=False, split_onset=False, split_dip=False, split_pitch=True, pitch_jump=1.0)
    notes, report = post.postprocess(np.array([[0.5, 1.5, 60.0]]), features, settings)
    assert len(notes) == 2
    assert notes[0, 2] == 60 and notes[1, 2] == 64
    assert abs(notes[1, 0] - 1.0) < 0.05
    assert report["cuts_pitch"] == 1


def test_repeated_note_is_split_at_new_attack(post, tmp_path):
    features = features_of(post, tmp_path, [(0.5, 0.95, 62), (1.0, 1.5, 62)], 2.0)
    settings = post.Settings(split=True, snap=False, split_dip=True, split_pitch=False, onset_threshold=3.0, dip_db=6.0)
    notes, _ = post.postprocess(np.array([[0.5, 1.5, 62.0]]), features, settings)
    assert len(notes) == 2
    assert np.all(notes[:, 2] == 62)
    assert abs(notes[1, 0] - 1.0) < 0.06


def test_steady_note_is_not_split(post, tmp_path):
    features = features_of(post, tmp_path, [(0.5, 1.5, 62)], 2.0)
    settings = post.Settings(split=True, snap=False, split_dip=True, split_pitch=True, pitch_jump=1.0)
    notes, _ = post.postprocess(np.array([[0.5, 1.5, 62.0]]), features, settings)
    assert len(notes) == 1


def test_snapping_moves_late_onsets_back(post, tmp_path):
    melody = [(0.5, 0.9, 60), (1.0, 1.4, 62), (1.5, 2.0, 64)]
    features = features_of(post, tmp_path, melody, 2.5)
    late = np.array([[start + 0.04, end, pitch] for start, end, pitch in melody])
    notes, report = post.postprocess(late, features, post.Settings(split=False, snap=True, snap_window=0.05))
    assert report["snapped"] == 3
    assert np.all(np.abs(notes[:, 0] - [0.5, 1.0, 1.5]) < 0.03)


def test_switches_off_change_nothing(post, tmp_path):
    features = features_of(post, tmp_path, [(0.5, 1.0, 60), (1.0, 1.5, 64)], 2.0)
    notes = np.array([[0.53, 1.5, 60.0]])
    out, _ = post.postprocess(notes, features, post.Settings(split=False, snap=False))
    assert np.array_equal(out, notes)


def test_midi_round_trip_is_scored_as_singing(post, scoring, tmp_path):
    notes = np.array([[0.5, 0.9, 60.0], [1.0, 1.4, 62.0]])
    path = tmp_path / "song.mid"
    post.write_midi_notes(notes, path)
    assert np.allclose(scoring.read_prediction(path), notes, atol=0.01)


def test_features_are_cached(post, tmp_path):
    path = tmp_path / "song.wav"
    soundfile.write(path, sing([(0.5, 1.0, 60)], 1.5), SAMPLE_RATE)
    cache = tmp_path / "cache" / "song.npz"
    first, cached = post.load_features(path, cache)
    assert not cached and cache.exists()
    second, cached = post.load_features(path, cache)
    assert cached
    assert np.array_equal(first.onset, second.onset)
    assert np.array_equal(np.isnan(first.f0), np.isnan(second.f0))


def test_tuned_split_rule_cuts_at_a_strong_attack(post, tmp_path):
    features = features_of(post, tmp_path, [(0.5, 0.9, 62), (1.0, 1.5, 62)], 2.0)
    notes, report = post.postprocess(np.array([[0.5, 1.5, 62.0]]), features, post.Settings(split=True))
    assert len(notes) == 2 and report["cuts_onset"] == 1
    assert abs(notes[1, 0] - 1.0) < 0.05
    assert "snapped" not in report


def test_default_settings_change_nothing(post, tmp_path):
    features = features_of(post, tmp_path, [(0.5, 0.9, 62), (1.0, 1.5, 62)], 2.0)
    original = np.array([[0.5, 1.5, 62.0]])
    notes, _ = post.postprocess(original, features, post.Settings())
    assert np.array_equal(notes, original)


def test_unchanged_notes_keep_their_exact_times(post, tmp_path):
    notes = np.array([[0.531, 0.947, 60.0], [1.0123, 1.4, 62.0]])
    post.write_midi_notes(notes, tmp_path / "model.mid", resolution=480)
    original, resolution = post.read_midi_notes(tmp_path / "model.mid")
    post.write_midi_notes(original, tmp_path / "copy.mid", resolution)
    copy, _ = post.read_midi_notes(tmp_path / "copy.mid")
    assert np.array_equal(original, copy)
