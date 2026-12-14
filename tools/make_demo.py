"""makes the demo/ folder: one sung clip, its human label, the baseline's and our model's transcription,
as MIDI and as audio, with the singing and each transcription side by side (left/right ear) and a piano roll

Clip: CSD English en047b, 21-40.5 s, cut in two rests of the singing; chosen as the window with the largest COnP gain
from the baseline to our final system (full fine-tune + overlapping pieces) where ours still makes some errors.

Run: .venv/bin/python tools/make_demo.py
"""

import importlib
import sys
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np
import pretty_midi
import soundfile
from matplotlib.patches import Patch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
common = importlib.import_module("00_common")
scoring = common.load_script("06")
PROJECT = common.PROJECT
OUT = PROJECT / "demo"

TEST_SET, RECORDING = "csd_test2", "en047b"
START, SECONDS = 21.0, 19.5
SAMPLE_RATE = 22050
VERSIONS = {"1_label": ("Human label", None), "2_baseline": ("Baseline YourMT3+", "baseline"),
            "3_ours": ("Ours: full fine-tune + overlapping pieces", "full_overlap")}
COLOURS = {"correct": "#1baf7a", "onset_off": "#2a78d6", "wrong_pitch": "#eb6834", "octave_error": "#eb6834",
           "merged": "#8a5cd6", "split": "#d6a52a", "missed": "#c3c2b7"}


def in_window(notes: np.ndarray) -> np.ndarray:
    """notes that start in the clip, shifted so the clip starts at 0 and cut at its end"""
    notes = notes[(notes[:, 0] >= START) & (notes[:, 0] < START + SECONDS)].copy()
    notes[:, :2] -= START
    notes[:, 1] = np.minimum(notes[:, 1], SECONDS)
    return notes


def play(notes: np.ndarray) -> np.ndarray:
    audio = np.zeros(int(SECONDS * SAMPLE_RATE))
    for onset, offset, pitch in notes:
        start, end = int(onset * SAMPLE_RATE), min(int(offset * SAMPLE_RATE), len(audio))
        if end <= start:
            continue
        time = np.arange(end - start) / SAMPLE_RATE
        frequency = 440 * 2 ** ((pitch - 69) / 12)
        tone = sum(np.sin(2 * np.pi * k * frequency * time) / k for k in (1, 2, 3))
        envelope = np.minimum(1, np.minimum(time / 0.01, (time[-1] - time) / 0.03 + 1e-9))
        audio[start:end] += 0.3 * tone * envelope
    return audio


def normalise(audio: np.ndarray) -> np.ndarray:
    return 0.9 * audio / max(np.abs(audio).max(), 1e-9)


def midi_track(notes: np.ndarray, name: str) -> pretty_midi.Instrument:
    track = pretty_midi.Instrument(program=pretty_midi.instrument_name_to_program("Alto Sax"), name=name)
    track.notes = [pretty_midi.Note(velocity=90, pitch=int(round(p)), start=float(a), end=float(b)) for a, b, p in notes]
    return track


def main() -> None:
    OUT.mkdir(exist_ok=True)
    audio_path = next(PROJECT / row["audio"] for row in common.read_split(TEST_SET) if row["id"] == RECORDING)
    dataset, _ = common.split_test_set(TEST_SET)
    notes = {"1_label": in_window(common.read_notes(common.LABELS / dataset / f"{RECORDING}.csv"))}
    for key, (_, run) in VERSIONS.items():
        if run:
            notes[key] = in_window(scoring.read_prediction(common.OUTPUTS / run / TEST_SET / "midi" / f"{RECORDING}.mid"))

    singing, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True, offset=START, duration=SECONDS)
    singing = normalise(singing)
    soundfile.write(OUT / "0_singing.wav", singing, SAMPLE_RATE)

    together = pretty_midi.PrettyMIDI()
    lines = []
    for key, (label, _) in VERSIONS.items():
        single = pretty_midi.PrettyMIDI()
        single.instruments.append(midi_track(notes[key], label))
        single.write(str(OUT / f"{key}.mid"))
        together.instruments.append(midi_track(notes[key], label))

        tones = normalise(play(notes[key]))
        soundfile.write(OUT / f"{key}.wav", tones, SAMPLE_RATE)
        stereo = np.stack([singing, tones[:len(singing)]], axis=1)
        soundfile.write(OUT / f"{key}_side_by_side.wav", stereo, SAMPLE_RATE)

        if key != "1_label":
            score = scoring.score(notes["1_label"], notes[key])
            errors = scoring.count_errors(notes["1_label"], notes[key])
            wrong = ", ".join(f"{n} {name.replace('_', ' ')}" for name, n in errors.items() if n and name != "correct")
            lines.append(f"| {label} | {len(notes[key])} | {score['COnP'][2]:.2f} | {score['COnPOff'][2]:.2f} | "
                         f"{errors['correct']} / {len(notes['1_label'])} | {wrong or 'none'} |")
    together.write(str(OUT / "all_three_tracks.mid"))

    # piano roll: the label in every row as a grey outline, each version's notes coloured by what happened to the label
    fig, axes = plt.subplots(3, 1, figsize=(15, 8.5), sharex=True, sharey=True)
    reference = notes["1_label"]
    for ax, (key, (label, _)) in zip(axes, VERSIONS.items()):
        if key == "1_label":
            for a, b, p in reference:
                ax.add_patch(Rectangle((a, p - 0.4), b - a, 0.8, color="#52514e"))
        else:
            kinds, owned, _ = scoring.note_errors(reference, notes[key])
            for (a, b, p), kind, preds in zip(reference, kinds, owned):
                ax.add_patch(Rectangle((a, p - 0.4), b - a, 0.8, fill=False, edgecolor="#9a998f", linewidth=1))
                for pa, pb, pp in preds:
                    ax.add_patch(Rectangle((pa, pp - 0.3), pb - pa, 0.6, color=COLOURS[kind[0]], alpha=0.9))
                if kind[0] == "missed":
                    ax.add_patch(Rectangle((a, p - 0.4), b - a, 0.8, color=COLOURS["missed"]))
            for pa, pb, pp in notes[key]:
                if not any(np.allclose([pa, pb, pp], row) for preds in owned for row in preds):
                    ax.add_patch(Rectangle((pa, pp - 0.3), pb - pa, 0.6, color="black"))
        ax.set_title(label, loc="left", fontsize=12, fontweight="bold")
        ax.set_ylabel("MIDI pitch")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_xlim(0, SECONDS)
    axes[0].set_ylim(reference[:, 2].min() - 3, reference[:, 2].max() + 3)
    axes[-1].set_xlabel(f"Time in the clip (s); the clip starts at {START:.1f} s of {RECORDING}")
    legend = [Patch(color=COLOURS[k], label=n) for k, n in [("correct", "correct"), ("onset_off", "start > 50 ms off"),
              ("wrong_pitch", "wrong pitch"), ("merged", "merged"), ("split", "split"), ("missed", "missed (label shown)")]]
    legend += [Patch(color="black", label="extra note"), Patch(fill=False, edgecolor="#9a998f", label="label")]
    fig.legend(handles=legend, loc="lower center", ncol=8, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / "piano_roll.png", dpi=160, bbox_inches="tight")

    readme = [
        "# Demo: one sung clip, three transcriptions", "",
        f"CSD English, song `{RECORDING}`, {START:.1f}–{START + SECONDS:.1f} s ({len(reference)} labelled notes). "
        "A test song: no model saw it in training. Made by `tools/make_demo.py`.", "",
        "## Files", "",
        "| File | What it is |", "|---|---|",
        "| `0_singing.wav` | the original singing (CSD, CC BY-NC-SA 4.0) |",
        "| `1_label.mid` / `.wav` | the human label |",
        "| `2_baseline.mid` / `.wav` | YourMT3+ as released |",
        "| `3_ours.mid` / `.wav` | our final system: full fine-tune (step 8000) with overlapping pieces |",
        "| `*_side_by_side.wav` | stereo: the singing in the left ear, the transcription played as tones in the right |",
        "| `all_three_tracks.mid` | the three transcriptions as three tracks, to open side by side in a MIDI editor |",
        "| `piano_roll.png` | the three piano rolls one above the other, coloured by error type |", "",
        "Listen to `1_label_side_by_side.wav`, then `2_baseline_…`, then `3_ours_…`: with headphones, the tones "
        "should follow the voice.", "",
        "## Scores on this clip", "",
        "| Version | Notes | COnP F1 | COnPOff F1 | Correct notes | Errors |", "|---|---|---|---|---|---|",
        *lines, "",
        "On the whole song, COnP goes from 0.66 (baseline) to 0.90 (ours) and COnPOff from 0.37 to 0.84.",
    ]
    (OUT / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"Saved {OUT.relative_to(PROJECT).as_posix()}/")


if __name__ == "__main__":
    main()
