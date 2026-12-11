"""makes short audio clips of the singing next to the transcriptions, for the presentation"""

import importlib
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
common = importlib.import_module("00_common")
PROJECT = common.PROJECT
OUT = common.OUTPUTS / "audio_examples"
SAMPLE_RATE = 22050
CLIP_SECONDS = 30

EXAMPLES = [("csd_test2", "en045b"), ("n20emv2_test", "1.19.a-17")]
MODELS = ["baseline", "decoder", "full"]


scoring = common.load_script("06")


def play(notes, seconds: float) -> np.ndarray:
    audio = np.zeros(int(seconds * SAMPLE_RATE))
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


def delay_ms(singing: np.ndarray, tones: np.ndarray) -> float:
    hop = 256
    a = librosa.onset.onset_strength(y=singing, sr=SAMPLE_RATE, hop_length=hop)
    b = librosa.onset.onset_strength(y=tones, sr=SAMPLE_RATE, hop_length=hop)
    n = min(len(a), len(b))
    a, b = a[:n] - a[:n].mean(), b[:n] - b[:n].mean()
    max_lag = int(0.5 * SAMPLE_RATE / hop)
    lags = range(-max_lag, max_lag + 1)
    best = max(lags, key=lambda lag: float(np.dot(a[max(0, -lag):n - max(0, lag)], b[max(0, lag):n - max(0, -lag)])))
    return 1000 * best * hop / SAMPLE_RATE


def song_scores(model: str, test_set: str, recording: str) -> tuple[float, float] | None:
    path = common.OUTPUTS / model / test_set / "scores.csv"
    if not path.exists():
        return None
    row = next((row for row in common.read_csv(path) if row["song"] == recording), None)
    return row and (float(row["COnP_F1"]), float(row["COnPOff_F1"]))


def main() -> None:
    lines = ["# Audio examples", "",
             "30 s clips for the presentation, made by `tools/make_audio_examples.py`. The notes are played as tones.",
             "`original*.wav` contain the dataset's singing, so they are not in git: run the script to make them.", "",
             "| Recording | Clip | Model | COnP F1 | COnPOff F1 | Delay against the singing |", "|---|---|---|---|---|---|"]
    for test_set, recording in EXAMPLES:
        dataset, _ = common.split_test_set(test_set)
        audio_path = next(PROJECT / row["audio"] for row in common.read_split(test_set) if row["id"] == recording)
        reference = common.read_notes(common.LABELS / dataset / f"{recording}.csv")

        start = max(0.0, float(reference[0][0]) - 1.0)
        singing, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True, offset=start, duration=CLIP_SECONDS)
        seconds = len(singing) / SAMPLE_RATE

        def clip(notes):
            return [[on - start, off - start, pitch] for on, off, pitch in notes if on >= start and on < start + seconds]

        folder = OUT / recording
        folder.mkdir(parents=True, exist_ok=True)
        singing = normalise(singing)
        soundfile.write(folder / "original.wav", singing, SAMPLE_RATE)
        soundfile.write(folder / "reference.wav", normalise(play(clip(reference), seconds)), SAMPLE_RATE)
        clip_text = f"{start:.0f}–{start + seconds:.0f} s"

        for model in MODELS:
            midi = common.OUTPUTS / model / test_set / "midi" / f"{recording}.mid"
            if not midi.exists():
                print(f"  {recording}: no {model} transcription, skipped")
                continue
            tones = normalise(play(clip(scoring.read_prediction(midi)), seconds))
            soundfile.write(folder / f"{model}.wav", tones, SAMPLE_RATE)
            if model in ("baseline", "full"):
                soundfile.write(folder / f"original+{model}.wav", normalise(singing + 0.6 * tones), SAMPLE_RATE)
            delay = delay_ms(singing, tones)
            scores = song_scores(model, test_set, recording)
            print(f"  {recording} {model}: COnP/COnPOff {scores}, delay {delay:+.0f} ms")
            lines.append(f"| {test_set} {recording} | {clip_text} | {model} | {scores[0]:.2f} | {scores[1]:.2f} | {delay:+.0f} ms |")

    lines += ["", "COnP and COnPOff are for the whole recording, not only the clip. The delay comes from the "
              "cross-correlation of the onset strengths of the singing and of the tones; under 50 ms means they line up."]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {OUT.relative_to(PROJECT).as_posix()}/")


if __name__ == "__main__":
    main()
