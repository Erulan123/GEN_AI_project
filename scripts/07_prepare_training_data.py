"""converts our training recordings to the format YourMT3+ trains on and adds them to its dataset list"""

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import soundfile
import torchaudio

sys.path.insert(0, str(Path(__file__).resolve().parent))
common = importlib.import_module("00_common")
PROJECT, YOURMT3_SRC, SPLITS, LABELS = common.PROJECT, common.YOURMT3_SRC, common.SPLITS, common.LABELS
OUT = common.DATA / "processed" / "yourmt3_train"
INDEXES = common.YOURMT3 / "data" / "yourmt3_indexes"
PRESETS = YOURMT3_SRC / "config" / "data_presets.py"

sys.path.insert(0, str(YOURMT3_SRC))

SAMPLE_RATE = 16000
SINGING = common.SINGING_PROGRAM

GROUPS = {
    "g8_train": lambda dataset, row: row["split"] == "train" and dataset in ("csd", "n20emv2"),
    "g8_valid": lambda dataset, row: row["split"] == "valid" and dataset == "n20emv2",
    "csd_debug": lambda dataset, row: row["split"] == "train" and dataset == "csd" and int(row["song"]) <= 10,
}

MARKER = "# ---- Added by MSGAI_Project_G8 scripts/07_prepare_training_data ----"
OUR_PRESETS = MARKER + '''
data_preset_single_cfg["g8"] = {  # real runs: CSD English 1-40 + N20EMv2 train, validated on N20EMv2 valid
    "eval_vocab": [SINGING_SOLO_CLASS],
    "dataset_name": "g8",
    "train_split": "train_vocal",
    "validation_split": "valid_vocal",
    "test_split": "valid_vocal",  # not used: we test with scripts 05 and 06
    "has_stem": False,
}
data_preset_single_cfg["csd_debug"] = {  # overfit test: 20 recordings, train = validation = test
    "eval_vocab": [SINGING_SOLO_CLASS],
    "dataset_name": "csd",
    "train_split": "debug_vocal",
    "validation_split": "debug_vocal",
    "test_split": "debug_vocal",
    "has_stem": False,
}
'''


def save_audio(src: Path, dst: Path) -> int:
    audio, sr = torchaudio.load(str(src))
    audio = torchaudio.functional.resample(audio.mean(dim=0), sr, SAMPLE_RATE)
    soundfile.write(dst, audio.numpy(), SAMPLE_RATE, subtype="PCM_16")
    return audio.shape[-1]


def save_notes(labels_csv: Path, folder: Path, id_key: str, recording_id: str) -> int:
    from utils.midi import note_event2midi
    from utils.note2event import note2note_event, sort_notes, trim_overlapping_notes, validate_notes
    from utils.note_event_dataclasses import Note

    notes = [Note(is_drum=False, program=SINGING, onset=float(row["onset_s"]), offset=float(row["offset_s"]),
                  pitch=int(round(float(row["midi_pitch"]))), velocity=1)
             for row in common.read_csv(labels_csv)]
    notes = trim_overlapping_notes(validate_notes(sort_notes(notes)))
    note_events = note2note_event(notes)
    note_event2midi(note_events, str(folder / "singing.mid"))

    info = {id_key: recording_id, "program": [SINGING], "is_drum": [0], "duration_sec": note_events[-1].time}
    np.save(folder / "singing_notes.npy", {**info, "notes": notes}, allow_pickle=True)
    np.save(folder / "singing_note_events.npy", {**info, "note_events": note_events}, allow_pickle=True)
    return len(notes)


def convert(dataset: str, row: dict) -> tuple[dict, str]:
    folder = OUT / dataset / row["id"]
    files = {name: folder / name for name in ("vocals.wav", "singing_notes.npy", "singing_note_events.npy", "singing.mid")}
    id_key = f"{dataset}_id"
    if all(path.exists() for path in files.values()):
        n_samples = soundfile.info(files["vocals.wav"]).frames
        message = "already done"
    else:
        folder.mkdir(parents=True, exist_ok=True)
        n_samples = save_audio(PROJECT / row["audio"], files["vocals.wav"])
        n_notes = save_notes(LABELS / dataset / f"{row['id']}.csv", folder, id_key, row["id"])
        message = f"{n_samples / SAMPLE_RATE:.1f} s, {n_notes} notes"
    entry = {
        id_key: row["id"],
        "n_frames": n_samples,
        "mix_audio_file": str(files["vocals.wav"]),
        "notes_file": str(files["singing_notes.npy"]),
        "note_events_file": str(files["singing_note_events.npy"]),
        "midi_file": str(files["singing.mid"]),
        "program": [SINGING],
        "is_drum": [0],
    }
    return entry, message


def add_presets() -> None:
    text = PRESETS.read_text(encoding="utf-8")
    if MARKER in text:
        text = text[:text.index(MARKER)]
    PRESETS.write_text(text.rstrip() + "\n\n\n" + OUR_PRESETS, encoding="utf-8")


def main() -> None:
    rows = []
    for dataset in ("csd", "n20emv2"):
        rows += [(dataset, row) for row in common.read_csv(SPLITS / f"{dataset}.csv")
                 if any(belongs(dataset, row) for belongs in GROUPS.values())]

    entries = {}
    for i, (dataset, row) in enumerate(rows, start=1):
        entries[dataset, row["id"]], message = convert(dataset, row)
        print(f"  [{i}/{len(rows)}] {dataset} {row['id']}: {message}")

    INDEXES.mkdir(parents=True, exist_ok=True)
    for name, belongs in GROUPS.items():
        members = [(dataset, row) for dataset, row in rows if belongs(dataset, row)]
        index = {i: entries[dataset, row["id"]] for i, (dataset, row) in enumerate(members)}
        hours = sum(entry["n_frames"] for entry in index.values()) / SAMPLE_RATE / 3600
        (INDEXES / f"{name}_vocal_file_list.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
        print(f"Index {name}: {len(members)} recordings, {hours:.1f} h of audio")

    add_presets()
    print(f"Dataset entries g8 and csd_debug added to {PRESETS.relative_to(PROJECT).as_posix()}")


if __name__ == "__main__":
    main()
