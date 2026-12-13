"""cuts a few clips of every dataset (TONAS left out) to hear what the singing and its labels are like

For each dataset, 4 recordings from different songs or singers, from any split. Every clip is at most 20 s and starts
at a label note picked at random (seed 0). In outputs/audio_data_overview/<dataset>/, per clip:
<id>_singing.wav          the original singing
<id>_label.wav            the human labels played as tones
<id>_singing+label.wav    singing in the left ear, labels in the right ear
<id>_label.mid            the labels as midi, at 120 bpm, starting at the clip's start
README.md lists every clip with a few numbers about its notes and a column for your own notes.
Not in git: the clips contain the datasets' singing.

Example: python tools/audio_data_overview.py
"""

import importlib
import sys
from pathlib import Path

import numpy as np
import soundfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
common = importlib.import_module("00_common")
post = common.load_script("12")

OUT = common.OUTPUTS / "audio_data_overview"
CLIP_SECONDS = 20.0
LEAD_IN = 0.5
PER_DATASET = 4
SEED = 0
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# folder: (dataset, rows to pick from, what to spread the picks over, description)
DATASETS = {
    "1_n20emv2": ("n20emv2", lambda row: True, None, "amateur singers, separated vocals of karaoke songs"),
    "2_csd_english": ("csd", lambda row: row["language"] == "english", "song", "one professional singer, English children's songs"),
    "3_csd_korean": ("csd", lambda row: row["language"] == "korean", "song", "the same singer, Korean children's songs"),
    "4_opencpop": ("opencpop", lambda row: True, "song", "one professional singer, Mandarin pop, one sentence per clip"),
    "5_ismir2014": ("ismir2014", lambda row: True, "singer", "untrained adults and children, short melodies"),
}
ISMIR_MIX = {"afemale": 1, "amale": 1, "child": 2}


def name(pitch: float) -> str:
    pitch = int(round(pitch))
    return f"{NAMES[pitch % 12]}{pitch // 12 - 1}"


def tones(notes: np.ndarray, length: int, rate: int) -> np.ndarray:
    audio = np.zeros(length)
    for onset, offset, pitch in notes:
        a, b = int(max(onset, 0) * rate), min(int(offset * rate), length)
        if b <= a:
            continue
        t = np.arange(b - a) / rate
        f = 440 * 2 ** ((pitch - 69) / 12)
        envelope = np.minimum(1, np.minimum(t / 0.01, (t[-1] - t) / 0.03 + 1e-9))
        audio[a:b] += sum(np.sin(2 * np.pi * k * f * t) / k for k in (1, 2, 3)) * envelope
    return audio


def normalise(audio: np.ndarray) -> np.ndarray:
    return 0.9 * audio / max(np.abs(audio).max(), 1e-9)


def pick(rows: list[dict], spread: str | None, rng: np.random.Generator) -> list[dict]:
    if spread == "singer":
        chosen = []
        for singer, count in ISMIR_MIX.items():
            group = [row for row in rows if row["singer"] == singer]
            chosen += [group[k] for k in rng.choice(len(group), size=count, replace=False)]
        return chosen
    if spread is None:
        return [rows[k] for k in rng.choice(len(rows), size=PER_DATASET, replace=False)]
    groups = sorted({row[spread] for row in rows})
    chosen = []
    for group in rng.choice(groups, size=PER_DATASET, replace=False):
        members = [row for row in rows if row[spread] == group]
        chosen.append(members[rng.integers(len(members))])
    return chosen


def cut(row: dict, dataset: str, folder: Path, rng: np.random.Generator) -> dict:
    notes = common.read_notes(common.LABELS / dataset / f"{row['id']}.csv")
    info = soundfile.info(str(common.PROJECT / row["audio"]))
    rate = int(info.samplerate)
    if info.duration <= CLIP_SECONDS:
        start = 0.0
    else:
        latest = info.duration - CLIP_SECONDS
        onsets = [onset - LEAD_IN for onset, _, _ in notes if onset - LEAD_IN <= latest]
        start = max(0.0, float(rng.choice(onsets))) if onsets else 0.0
    end = min(info.duration, start + CLIP_SECONDS)
    audio, _ = soundfile.read(str(common.PROJECT / row["audio"]), start=int(start * rate), stop=int(end * rate),
                              always_2d=True)
    singing = normalise(audio.mean(axis=1))

    inside = notes[(notes[:, 1] > start) & (notes[:, 0] < end)].copy()
    inside[:, :2] = np.clip(inside[:, :2] - start, 0, end - start)
    label = normalise(tones(inside, len(singing), rate))

    soundfile.write(folder / f"{row['id']}_singing.wav", singing, rate)
    soundfile.write(folder / f"{row['id']}_label.wav", label, rate)
    soundfile.write(folder / f"{row['id']}_singing+label.wav", np.stack([singing, label], axis=1), rate)
    rounded = inside.copy()
    rounded[:, 2] = np.round(rounded[:, 2])
    post.write_midi_notes(common.clean_notes(rounded), folder / f"{row['id']}_label.mid")

    lengths = inside[:, 1] - inside[:, 0]
    fractional = np.abs(inside[:, 2] - np.round(inside[:, 2])).max() > 0.01 if len(inside) else False
    return {
        "clip": row["id"], "split": row["split"],
        "who": row.get("singer") or row.get("language") or "",
        "in recording": f"{start:.0f}–{end:.0f} s of {info.duration:.0f} s",
        "notes": len(inside),
        "notes per s": f"{len(inside) / (end - start):.1f}",
        "median note": f"{1000 * np.median(lengths):.0f} ms" if len(inside) else "",
        "range": f"{name(inside[:, 2].min())}–{name(inside[:, 2].max())}" if len(inside) else "",
        "pitch": "fractional" if fractional else "whole semitones",
    }


def main() -> None:
    rng = np.random.default_rng(SEED)
    lines = ["# Audio data overview", "",
             "4 clips per dataset (TONAS left out), made by `tools/audio_data_overview.py`, to hear what the singing and "
             "the human labels are like. Each clip is at most 20 s.", "",
             "- `<id>_singing+label.wav`: singing in the **left** ear, labels as tones in the **right** ear "
             "(use headphones; listen to one ear at a time to compare).",
             "- `<id>_singing.wav` and `<id>_label.wav`: the two halves on their own. `<id>_label.mid`: the labels as midi "
             "(120 bpm).",
             "- Not in git: the clips contain the datasets' singing. Run the script again to make them.", ""]
    for folder_name, (dataset, keep, spread, description) in DATASETS.items():
        rows = [row for row in common.read_csv(common.SPLITS / f"{dataset}.csv")
                if row["split"] != "excluded" and keep(row)]
        folder = OUT / folder_name
        folder.mkdir(parents=True, exist_ok=True)
        clips = [cut(row, dataset, folder, rng) for row in pick(rows, spread, rng)]
        lines += [f"## {folder_name}: {description}", "",
                  "| " + " | ".join(clips[0]) + " | my notes |", "|" + "---|" * (len(clips[0]) + 1)]
        lines += ["| " + " | ".join(str(value) for value in clip.values()) + " | |" for clip in clips]
        lines.append("")
        print(f"{folder_name}: " + ", ".join(clip["clip"] for clip in clips))
    lines += ["Notes per s, median note and range are for the labels inside the clip. \"fractional\" means the labels "
              "give pitches between semitones (the midi file rounds them)."]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {common.relative(OUT)}/")


if __name__ == "__main__":
    main()
