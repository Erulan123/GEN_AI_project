"""puts the notes of every dataset in the same csv format (onset, offset, pitch) and checks them"""

import csv
import importlib
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pretty_midi
import soundfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
common = importlib.import_module("00_common")
PROJECT, SPLITS, LABELS = common.PROJECT, common.SPLITS, common.LABELS

SINGING_RANGE = common.SINGING_RANGE
KNOWN_PROBLEMS = {
    "kr039a": "labels about 0.25 s late compared with the audio",
    "kr039b": "labels about 0.25 s late compared with the audio",
}


def read_csd_csv(path: Path) -> list[list[float]]:
    with open(path, newline="", encoding="utf-8") as file:
        return [[float(row["start"]), float(row["end"]), float(row["pitch"])]
                for row in csv.DictReader(file)]


@lru_cache
def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_n20emv2_json(path: Path, recording_id: str) -> list[list[float]]:
    return load_json(path)[recording_id]["midi"]


def read_tonas_notes(path: Path) -> list[list[float]]:
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    tuning = float(lines[0]) / 100
    notes = []
    for line in lines[1:]:
        onset, duration, pitch, _energy = (float(value) for value in line.split(","))
        notes.append([onset, onset + duration, round(pitch - tuning, 2)])
    return notes


@lru_cache
def load_opencpop(path: Path) -> dict[str, list[str]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return {line.split("|")[0]: line.split("|") for line in lines}


CONSONANTS = {"b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "j", "q", "x",
              "zh", "ch", "sh", "r", "z", "c", "s", "y", "w"}


def read_opencpop(path: Path, recording_id: str) -> list[list[float]]:
    _, _, phonemes, note_names, note_lengths, phoneme_lengths, slurs = load_opencpop(path)[recording_id]
    rows = zip(phonemes.split(), note_names.split(), note_lengths.split(),
               [float(x) for x in phoneme_lengths.split()], slurs.split(), strict=True)

    notes, time, previous, full_start = [], 0.0, None, 0.0
    for phoneme, name, note_length, phoneme_length, slur in rows:
        if name != "rest":
            current = notes[-1] if notes else None
            same_note = (previous == (name, note_length) and slur == "0" and phoneme not in CONSONANTS
                         and current and current[1] == time
                         and time - full_start < float(note_length) - 0.01)
            if same_note:
                current[1] = time + phoneme_length
            else:
                full_start = time
                start = time + phoneme_length if phoneme in CONSONANTS else time
                pitch = pretty_midi.note_name_to_number(name.split("/")[0])
                notes.append([start, time + phoneme_length, pitch])
        previous = (name, note_length)
        time += phoneme_length
    return notes


def read_ismir2014(path: Path) -> list[list[float]]:
    return [[float(x) for x in line.split()[:3]] for line in path.read_text().splitlines() if line.strip()]


def read_labels(path: Path, recording_id: str) -> np.ndarray:
    if path.suffix == ".csv":
        notes = read_csd_csv(path)
    elif path.suffix == ".json":
        notes = read_n20emv2_json(path, recording_id)
    elif path.name.endswith(".notes.Corrected"):
        notes = read_tonas_notes(path)
    elif path.name == "transcriptions.txt":
        notes = read_opencpop(path, recording_id)
    elif path.name.endswith(".GroundTruth.txt"):
        notes = read_ismir2014(path)
    else:
        raise ValueError(f"Unknown label format: {path}")
    notes = np.array(notes, dtype=float).reshape(-1, 3)
    return notes[np.argsort(notes[:, 0], kind="stable")]


def check(recording_id: str, notes: np.ndarray, audio_seconds: float) -> tuple[np.ndarray, list[str]]:
    problems = []
    if recording_id in KNOWN_PROBLEMS:
        problems.append(KNOWN_PROBLEMS[recording_id])

    no_length = notes[:, 1] <= notes[:, 0]
    if no_length.any():
        problems.append(f"{no_length.sum()} note(s) with no length (removed)")
        notes = notes[~no_length]

    if len(notes) == 0:
        return notes, problems + ["no notes"]

    overlapping = (notes[1:, 0] < notes[:-1, 1] - 0.001).sum()
    if overlapping:
        problems.append(f"{overlapping} note(s) overlap the next one")

    low, high = SINGING_RANGE
    out_of_range = ((notes[:, 2] < low) | (notes[:, 2] > high)).sum()
    if out_of_range:
        problems.append(f"{out_of_range} pitch(es) outside MIDI {low}-{high}")

    if notes[-1, 1] > audio_seconds + 0.1:
        problems.append(f"last note ends at {notes[-1, 1]:.1f} s, audio is {audio_seconds:.1f} s")

    return notes, problems


def save_notes(notes: np.ndarray, path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["onset_s", "offset_s", "midi_pitch"])
        writer.writerows(notes.tolist())


def main() -> None:
    for split_file in sorted(SPLITS.glob("*.csv")):
        dataset = split_file.stem
        recordings = common.read_csv(split_file)

        out_dir = LABELS / dataset
        out_dir.mkdir(parents=True, exist_ok=True)
        report = []
        for row in recordings:
            notes = read_labels(PROJECT / row["labels"], row["id"])
            audio_seconds = soundfile.info(PROJECT / row["audio"]).duration
            notes, problems = check(row["id"], notes, audio_seconds)
            save_notes(notes, out_dir / f"{row['id']}.csv")
            report.append({"id": row["id"], "split": row["split"], "notes": len(notes),
                           "audio_seconds": round(audio_seconds, 2), "problems": "; ".join(problems)})

        common.write_csv(LABELS / f"{dataset}_check.csv", report)

        flagged = [row for row in report if row["problems"]]
        total_notes = sum(row["notes"] for row in report)
        print(f"{dataset}: {len(report)} recordings, {total_notes} notes, {len(flagged)} with problems")
        for row in flagged:
            print(f"  {row['id']}: {row['problems']}")
    print(f"\nSaved in {LABELS.relative_to(PROJECT).as_posix()}/")


if __name__ == "__main__":
    main()
