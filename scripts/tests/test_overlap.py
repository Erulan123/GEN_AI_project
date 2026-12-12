"""tests the half-piece shift of 05 (--shift) and the joining of the normal and shifted runs (13)"""

import importlib
from dataclasses import dataclass

import pretty_midi
import pytest

common = importlib.import_module("00_common")


@pytest.fixture(scope="module")
def overlap():
    return common.load_script("13")


@dataclass
class FakeNote:
    is_drum: bool
    program: int
    onset: float
    offset: float
    pitch: int
    velocity: int


def test_shift_notes_moves_back_and_drops_notes_in_the_padding(transcribe):
    notes = [FakeNote(False, 100, 0.2, 0.5, 60, 1),   # inside the padding: dropped
             FakeNote(False, 100, 0.9, 1.3, 62, 1),   # starts in the padding: cut to start at 0
             FakeNote(False, 100, 2.0, 2.5, 64, 1)]
    shifted = transcribe.shift_notes(notes, 1.024)
    assert [(n.onset, n.pitch) for n in shifted] == [(0.0, 62), (pytest.approx(0.976), 64)]
    assert shifted[0].offset == pytest.approx(1.3 - 1.024)
    assert shifted[1].offset == pytest.approx(2.5 - 1.024)


def test_border_zones(overlap):
    piece = overlap.PIECE
    assert overlap.from_normal(0.0) and overlap.from_normal(0.3)            # 0 s is not a border
    assert overlap.from_normal(piece / 2) and overlap.from_normal(piece * 1.5)
    assert not overlap.from_normal(piece - 0.03) and not overlap.from_normal(piece + 0.4)
    assert not overlap.from_normal(3 * piece - 0.5)
    edge = overlap.MARGIN
    assert overlap.from_normal(piece - edge - 0.001) and overlap.from_normal(piece + edge + 0.001)
    assert not overlap.from_normal(piece - edge + 0.001) and not overlap.from_normal(piece + edge - 0.001)


def midi(notes: list[tuple[float, float, int]], program: int = 100) -> pretty_midi.PrettyMIDI:
    out = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=program)
    instrument.notes = [pretty_midi.Note(100, pitch, start, end) for start, end, pitch in notes]
    out.instruments.append(instrument)
    return out


def test_join_takes_each_note_from_one_run(overlap):
    piece = overlap.PIECE
    normal = midi([(0.5, 0.8, 60), (piece - 0.02, piece + 0.3, 62), (piece + 1.0, piece + 1.2, 64)])
    shifted = midi([(0.5, 0.8, 70), (piece - 0.02, piece + 0.3, 72), (piece + 1.0, piece + 1.2, 74)])
    joined, n_normal, n_shifted = overlap.join(normal, shifted)
    assert (n_normal, n_shifted) == (2, 1)
    notes = joined.instruments[0].notes
    assert [n.pitch for n in notes] == [60, 72, 64]
    assert joined.instruments[0].program == 100


def test_join_cuts_overlapping_notes_and_drops_doubles(overlap):
    piece = overlap.PIECE
    edge = piece - overlap.MARGIN
    # normal run: a note just outside the border zone; the shifted run has the same note starting just inside it
    normal = midi([(edge - 0.003, edge + 0.2, 62), (edge + 0.3, edge + 0.6, 64)])
    shifted = midi([(edge + 0.001, edge + 0.2, 62), (edge + 0.29, edge + 0.5, 64), (edge + 0.5, edge + 0.7, 64)])
    joined, n_normal, n_shifted = overlap.join(normal, shifted)
    notes = [(round(n.start - edge, 3), round(n.end - edge, 3), n.pitch) for n in joined.instruments[0].notes]
    assert notes == [(-0.003, 0.2, 62), (0.29, 0.5, 64), (0.5, 0.7, 64)]
    assert (n_normal, n_shifted) == (1, 2)
