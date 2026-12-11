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
    original, resolution, _ = post.read_midi_notes(tmp_path / "model.mid")
    post.write_midi_notes(original, tmp_path / "copy.mid", resolution)
    copy, _, _ = post.read_midi_notes(tmp_path / "copy.mid")
    assert np.array_equal(original, copy)


def test_merge_joins_a_note_written_in_two_pieces(post, tmp_path):
    features = features_of(post, tmp_path, [(0.5, 1.5, 62)], 2.0)
    notes = np.array([[0.5, 0.98, 62.0], [1.0, 1.5, 62.0]])
    out, report = post.postprocess(notes, features, post.Settings(merge=True, merge_gap=0.03, merge_onset=3.0))
    assert report["merged"] == 1
    assert np.allclose(out, [[0.5, 1.5, 62.0]])


def test_merge_keeps_a_repeated_note_with_a_new_attack(post, tmp_path):
    features = features_of(post, tmp_path, [(0.5, 0.95, 62), (1.0, 1.5, 62)], 2.0)
    notes = np.array([[0.5, 0.98, 62.0], [1.0, 1.5, 62.0]])
    out, _ = post.postprocess(notes, features, post.Settings(merge=True, merge_gap=0.03, merge_onset=3.0))
    assert len(out) == 2
    out, _ = post.postprocess(notes, features, post.Settings(merge=True, merge_gap=0.03, merge_onset=0.0))
    assert len(out) == 1


def test_merge_needs_the_same_pitch_and_a_short_gap(post, tmp_path):
    features = features_of(post, tmp_path, [(0.5, 1.5, 62)], 2.0)
    notes = np.array([[0.5, 0.9, 62.0], [1.0, 1.2, 62.0], [1.21, 1.5, 64.0]])
    out, report = post.postprocess(notes, features, post.Settings(merge=True, merge_gap=0.03))
    assert report["merged"] == 0 and len(out) == 3


def test_delete_removes_short_and_unvoiced_notes(post, tmp_path):
    features = features_of(post, tmp_path, [(0.5, 1.0, 60)], 2.0)
    notes = np.array([[0.5, 1.0, 60.0], [1.2, 1.22, 60.0], [1.4, 1.8, 62.0]])
    out, report = post.postprocess(notes, features, post.Settings(delete=True, delete_short=0.05, delete_voiced=0.0))
    assert report["deleted"] == 1 and len(out) == 2
    out, report = post.postprocess(notes, features, post.Settings(delete=True, delete_short=0.0, delete_voiced=0.3))
    assert report["deleted"] == 2
    assert np.allclose(out, [[0.5, 1.0, 60.0]])


def test_pitch_fix_uses_the_sung_pitch(post, tmp_path):
    features = features_of(post, tmp_path, [(0.5, 1.0, 60), (1.0, 1.5, 64)], 2.0)
    notes = np.array([[0.5, 1.0, 60.0], [1.0, 1.5, 62.0]])
    out, report = post.postprocess(notes, features, post.Settings(pitch_fix=True))
    assert report["pitch_changed"] == 1
    assert list(out[:, 2]) == [60, 64]


def test_tuning_is_taken_out_before_rounding(post, tmp_path):
    """a singer 0.4 semitones sharp on the whole song, who goes 0.6 sharp on the last note: that note is still the
    written one once the tuning is taken out, and only rounding without the tuning would move it up"""
    sharp = [(0.3, 0.6, 60.4), (0.6, 0.9, 62.4), (0.9, 1.2, 64.4), (1.2, 1.5, 62.4), (1.5, 1.8, 64.6)]
    features = features_of(post, tmp_path, sharp, 2.0)
    assert abs(post.tuning_of(features) - 0.43) < 0.1
    notes = np.array([[start, end, round(pitch - 0.4)] for start, end, pitch in sharp], dtype=float)
    _, report = post.postprocess(notes, features, post.Settings(pitch_fix=True, pitch_fix_min=0.3))
    assert report["pitch_changed"] == 0
    out, report = post.postprocess(notes, features, post.Settings(pitch_fix=True, pitch_fix_min=0.3,
                                                                  pitch_fix_tuning=False))
    assert report["pitch_changed"] == 1 and out[-1, 2] == 65


def test_other_programs_fill_only_the_gaps(post, tmp_path):
    import pretty_midi

    midi = pretty_midi.PrettyMIDI(resolution=480, initial_tempo=120.0)
    voice, piano = pretty_midi.Instrument(program=100), pretty_midi.Instrument(program=0)
    voice.notes.append(pretty_midi.Note(velocity=100, pitch=60, start=0.5, end=1.0))
    piano.notes += [pretty_midi.Note(velocity=100, pitch=60, start=0.6, end=0.9),
                    pretty_midi.Note(velocity=100, pitch=62, start=1.0, end=1.5),
                    pretty_midi.Note(velocity=100, pitch=66, start=1.0, end=1.4)]
    midi.instruments += [voice, piano]
    path = tmp_path / "mixed.mid"
    midi.write(str(path))
    notes, _, added = post.read_midi_notes(path)
    assert len(notes) == 1 and added == 0
    notes, _, added = post.read_midi_notes(path, other_programs=True)
    assert added == 1 and np.allclose(notes[:, 2], [60, 62])
    notes, _, added = post.read_midi_notes(path, other_programs=True, other_overlap=True)
    assert added == 3 and len(notes) == 4
