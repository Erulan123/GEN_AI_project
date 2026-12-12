"""joins a normal run and a run shifted by half a piece, so that no note is taken from close to a piece border

YourMT3+ cuts the audio into 2.048 s pieces with no overlap, and a sung note that starts less than 50 ms before a
border is missed 24-27% of the time, against 3% inside a piece (tools/piece_borders.py). The shifted run
(05_transcribe.py --shift 1.024) has its borders in the middle of the normal run's pieces. For each song, a note is
taken from the normal run if it starts at least MARGIN (0.512 s, a quarter of a piece) from a border of the normal
run, otherwise from the shifted run. So every note comes from a run where its start is at least about 0.5 s from
a border. The start of the recording (0 s) is not a border, because nothing is cut there. No retraining.

Where the two runs meet, the same sung note can come from both (its start is 0.509 s from a border in one run and
0.513 s in the other): if two notes of the same pitch overlap by more than half of the shorter one, only the first is
kept. A note that overlaps the next note of the same pitch less than that is cut where the next one starts, as in the
model's own output; otherwise the note-off of the first would end the second in the MIDI file.

Output: outputs/<out>/<test set>/midi/<id>.mid and overlap_info.json (how many notes came from each run).
Example: python scripts/13_overlap.py
         python scripts/13_overlap.py --normal full --shifted full_shift --out full_overlap --test-sets csd_test2
"""

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pretty_midi

sys.path.insert(0, str(Path(__file__).resolve().parent))
common = importlib.import_module("00_common")

PIECE = 32767 / 16000
MARGIN = PIECE / 4


def border_distance(times: np.ndarray) -> np.ndarray:
    """seconds to the nearest border of the normal run, at PIECE, 2 PIECE, ...; 0 s is not a cut"""
    nearest = np.maximum(np.round(times / PIECE), 1)
    return np.abs(times - nearest * PIECE)


def from_normal(onset: float, margin: float = MARGIN) -> bool:
    return bool(border_distance(np.array([onset]))[0] >= margin)


def tidy(notes: list[tuple[pretty_midi.Note, int]]) -> tuple[list[tuple[pretty_midi.Note, int]], int]:
    """drops a note that is mostly the same as an earlier note of the same pitch, and cuts a note where the next one of
    the same pitch starts; returns the notes left and how many were dropped"""
    kept, last, dropped = [], {}, 0
    for note, source in sorted(notes, key=lambda item: (item[0].start, item[0].pitch)):
        previous = last.get(note.pitch)
        if previous is not None and note.start < previous.end:
            shared = min(previous.end, note.end) - note.start
            if shared > 0.5 * min(previous.end - previous.start, note.end - note.start):
                dropped += 1
                continue
            previous.end = note.start
        kept.append((note, source))
        last[note.pitch] = note
    return kept, dropped


def join(normal: pretty_midi.PrettyMIDI, shifted: pretty_midi.PrettyMIDI,
         margin: float = MARGIN) -> tuple[pretty_midi.PrettyMIDI, int, int]:
    """the joined MIDI, and how many notes came from the normal and from the shifted run"""
    joined = pretty_midi.PrettyMIDI()
    instruments: dict[tuple[int, bool], pretty_midi.Instrument] = {}
    candidates: dict[tuple[int, bool], list[tuple[pretty_midi.Note, int]]] = {}

    for source_index, (run, keep_normal_side) in enumerate(((normal, True), (shifted, False))):
        for source in run.instruments:
            key = (source.program, source.is_drum)
            instruments.setdefault(key, pretty_midi.Instrument(program=source.program, is_drum=source.is_drum,
                                                               name=source.name))
            for note in source.notes:
                if from_normal(note.start, margin) == keep_normal_side:
                    copy = pretty_midi.Note(note.velocity, note.pitch, note.start, note.end)
                    candidates.setdefault(key, []).append((copy, source_index))

    counts = [0, 0]
    for key, instrument in instruments.items():
        kept, _ = tidy(candidates.get(key, []))
        instrument.notes = [note for note, _ in kept]
        for _, source_index in kept:
            counts[source_index] += 1
        if instrument.notes:
            joined.instruments.append(instrument)
    return joined, counts[0], counts[1]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Join a normal and a half-piece-shifted run away from the borders.")
    parser.add_argument("--normal", default="full", help="run with the normal borders (default: full)")
    parser.add_argument("--shifted", default="full_shift", help="run made with --shift 1.024 (default: full_shift)")
    parser.add_argument("--out", default="full_overlap", help="folder under outputs/ (default: full_overlap)")
    parser.add_argument("--margin", type=float, default=MARGIN,
                        help=f"take a note from the shifted run if it starts closer than this to a border "
                             f"(default: {MARGIN:.3f} s, a quarter of a piece)")
    parser.add_argument("--test-sets", nargs="+", default=list(common.TEST_SETS))
    args = parser.parse_args(argv)

    for test_set in args.test_sets:
        normal_dir = common.OUTPUTS / args.normal / test_set / "midi"
        shifted_dir = common.OUTPUTS / args.shifted / test_set / "midi"
        if not normal_dir.exists() or not shifted_dir.exists():
            print(f"{test_set}: no midi in {common.relative(normal_dir)} or {common.relative(shifted_dir)}, skipped")
            continue
        out_dir = common.OUTPUTS / args.out / test_set
        (out_dir / "midi").mkdir(parents=True, exist_ok=True)

        songs, total = [], [0, 0]
        for row in common.read_split(test_set):
            normal_path, shifted_path = normal_dir / f"{row['id']}.mid", shifted_dir / f"{row['id']}.mid"
            if not normal_path.exists() or not shifted_path.exists():
                print(f"  {row['id']}: missing in one of the runs, skipped")
                continue
            joined, n_normal, n_shifted = join(pretty_midi.PrettyMIDI(str(normal_path)),
                                               pretty_midi.PrettyMIDI(str(shifted_path)), args.margin)
            joined.write(str(out_dir / "midi" / f"{row['id']}.mid"))
            songs.append({"id": row["id"], "notes_from_normal": n_normal, "notes_from_shifted": n_shifted})
            total[0] += n_normal
            total[1] += n_shifted

        info = {"normal_run": args.normal, "shifted_run": args.shifted, "margin_s": args.margin, "piece_s": PIECE,
                "recordings": len(songs), "notes_from_normal": total[0], "notes_from_shifted": total[1],
                "songs": songs}
        with open(out_dir / "overlap_info.json", "w", encoding="utf-8") as file:
            json.dump(info, file, indent=2)
        print(f"{test_set}: {len(songs)} songs, {total[0]} notes from {args.normal}, {total[1]} from {args.shifted}"
              f" -> {common.relative(out_dir)}")


if __name__ == "__main__":
    main()
