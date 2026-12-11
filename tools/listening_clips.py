"""cuts short clips of the singing around the notes worth listening to, with the label, the model and the rule as midi

Three checks, each a folder under outputs/listening/ (not in git: the clips contain the datasets' singing):
1_border_missed   full fine-tune, test sets: sung notes that start less than 50 ms before a 2.048 s piece border
                  and that the model missed (tools/piece_borders.py). Question: is the note really sung?
2_delete_short    full fine-tune, N20EMv2 *valid* (so that listening can decide on the rule without looking at a
                  test set): notes shorter than 50 ms that the delete rule removes. Question: real note or glitch?
3_pitch_fix       full fine-tune, test sets: notes whose pitch the pYIN check changed, some it fixed, some it broke,
                  and octave jumps on TONAS. Question: which pitch is sung, the model's or pYIN's?

Every clip is 4 s long and the note to listen to sits at 2.0 s, which is bar 2 at 120 bpm. In each clip folder:
singing.wav (the original singing, not resampled), label.mid, model.mid, rule.mid (checks 2 and 3), and
preview.wav (singing on the left, the model's notes as tones on the right) for a quick listen without a DAW.
The midi files are at 120 bpm, so in a DAW set the tempo to 120 and switch warping off for singing.wav.
outputs/listening/README.md lists every clip with what to listen for, and answers.csv has a column to fill in.

Example: python tools/listening_clips.py
"""

import importlib
import sys
from pathlib import Path

import numpy as np
import soundfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
common = importlib.import_module("00_common")
scoring = common.load_script("06")
post = common.load_script("12")

PIECE = 32767 / 16000
OUT = common.OUTPUTS / "listening"
BEFORE, AFTER = 2.0, 2.0
SEED = 0
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def name(pitch: float) -> str:
    pitch = int(round(pitch))
    return f"{NAMES[pitch % 12]}{pitch // 12 - 1}"


def notes_of(run: str, test_set: str, recording: str) -> np.ndarray:
    return scoring.read_prediction(common.OUTPUTS / run / test_set / "midi" / f"{recording}.mid")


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


def write_clip(folder: Path, audio_path: Path, at: float, versions: dict[str, np.ndarray]) -> float:
    """cuts BEFORE + AFTER seconds around `at`, writes the singing and each version's notes moved to the clip's
    time; returns the clip's start in the recording"""
    folder.mkdir(parents=True, exist_ok=True)
    info = soundfile.info(str(audio_path))
    start = max(0.0, at - BEFORE)
    audio, rate = soundfile.read(str(audio_path), start=int(start * rate_of(info)),
                                 stop=int(min(info.duration, at + AFTER) * rate_of(info)), always_2d=True)
    singing = audio.mean(axis=1)
    soundfile.write(folder / "singing.wav", singing, rate)
    length = (BEFORE + AFTER) if start > 0 else at + AFTER
    for version, notes in versions.items():
        inside = notes[(notes[:, 1] > start) & (notes[:, 0] < start + length)].copy()
        inside[:, :2] = np.clip(inside[:, :2] - start, 0, length)
        post.write_midi_notes(common.clean_notes(inside), folder / f"{version}.mid")
    model = versions["model"]
    shifted = model.copy()
    shifted[:, :2] -= start
    played = tones(shifted, len(singing), rate)
    stereo = np.stack([singing / max(np.abs(singing).max(), 1e-9),
                       played / max(np.abs(played).max(), 1e-9)], axis=1) * 0.9
    soundfile.write(folder / "preview.wav", stereo, rate)
    return start


def rate_of(info) -> int:
    return int(info.samplerate)


def border_missed(rng: np.random.Generator) -> list[dict]:
    rows, wanted = [], {"n20emv2_test": 2, "csd_test2": 2, "ismir2014_test": 2, "opencpop_test": 1, "csd_test3": 1}
    for test_set, count in wanted.items():
        dataset, _ = common.split_test_set(test_set)
        found = []
        for row in common.read_split(test_set):
            reference = common.read_notes(common.LABELS / dataset / f"{row['id']}.csv")
            labels, _, _ = scoring.note_errors(reference, notes_of("full", test_set, row["id"]))
            for note, label in zip(reference, labels, strict=True):
                border = np.ceil(note[0] / PIECE) * PIECE
                if label == ["missed"] and note[1] > border and border - note[0] < 0.05:
                    found.append((row, note, border))
        for k in rng.choice(len(found), size=min(count, len(found)), replace=False):
            row, note, border = found[k]
            reference = common.read_notes(common.LABELS / dataset / f"{row['id']}.csv")
            folder = OUT / "1_border_missed" / f"{len(rows) + 1:02d}_{test_set}_{row['id']}_{note[0]:.2f}s"
            start = write_clip(folder, common.PROJECT / row["audio"], border,
                               {"label": reference, "model": notes_of("full", test_set, row["id"])})
            rows.append({"check": "1_border_missed", "clip": folder.name, "test_set": test_set, "recording": row["id"],
                         "time_in_recording_s": round(note[0], 2),
                         "what_happened": f"label: {name(note[2])} from {note[0] - start:.2f} to {note[1] - start:.2f} s "
                                          f"in the clip; the piece border is at {border - start:.2f} s; the model "
                                          "wrote nothing there",
                         "listen_for": "Is that note clearly sung (then the model really dropped it), or is it hard "
                                       "to hear or wrongly labelled?"})
    return rows


def delete_short(rng: np.random.Generator) -> list[dict]:
    run, test_set = "full/valid/step8000", common.VALID_SET
    dataset, _ = common.split_test_set(test_set)
    found = {"lost a right-pitch note": [], "lost a wrong-pitch note": [], "removed a fake note": [],
             "removed a piece of a split note": []}
    for row in common.read_split(test_set):
        reference = common.read_notes(common.LABELS / dataset / f"{row['id']}.csv")
        model = notes_of(run, test_set, row["id"])
        labels, got, _ = scoring.note_errors(reference, model)
        owner = {}
        for i, preds in enumerate(got):
            for pred in preds:
                owner[tuple(pred)] = i
        for note in model:
            if note[1] - note[0] >= 0.05:
                continue
            i = owner.get(tuple(note))
            if i is None:
                kind = "removed a fake note"
            elif labels[i] == ["split"]:
                kind = "removed a piece of a split note"
            elif "wrong_pitch" in labels[i] or "octave_error" in labels[i]:
                kind = "lost a wrong-pitch note"
            elif labels[i][0] in ("correct", "onset_off"):
                kind = "lost a right-pitch note"
            else:
                continue
            found[kind].append((row, note, reference, model, None if i is None else reference[i]))
    rows = []
    for kind, count in (("lost a right-pitch note", 3), ("lost a wrong-pitch note", 3), ("removed a fake note", 1),
                        ("removed a piece of a split note", 1)):
        for k in rng.choice(len(found[kind]), size=min(count, len(found[kind])), replace=False):
            row, note, reference, model, ref = found[kind][k]
            after = model[model[:, 1] - model[:, 0] >= 0.05]
            folder = OUT / "2_delete_short" / f"{len(rows) + 1:02d}_{row['id']}_{note[0]:.2f}s"
            start = write_clip(folder, common.PROJECT / row["audio"], note[0],
                               {"label": reference, "model": model, "rule": after})
            label_text = f"; the label has {name(ref[2])} there" if ref is not None else "; the label has no note there"
            rows.append({"check": "2_delete_short", "clip": folder.name, "test_set": test_set, "recording": row["id"],
                         "time_in_recording_s": round(note[0], 2),
                         "what_happened": f"{kind}: the model wrote {name(note[2])} for {1000 * (note[1] - note[0]):.0f} ms "
                                          f"at {note[0] - start:.2f} s in the clip{label_text}; rule.mid is without it",
                         "listen_for": "Is there a real short sung note there (grace note, quick ornament, a fast "
                                       "syllable), or a glitch (breath, consonant, scoop into the next note)?"})
    return rows


def pitch_fix(rng: np.random.Generator) -> list[dict]:
    found = {"fixed": [], "broke": [], "octave jump": []}
    for test_set in ("n20emv2_test", "csd_test2", "ismir2014_test", "tonas_test"):
        dataset, _ = common.split_test_set(test_set)
        for row in common.read_split(test_set):
            reference = common.read_notes(common.LABELS / dataset / f"{row['id']}.csv")
            model = notes_of("full", test_set, row["id"])
            after = notes_of("full_post_pitch_fix", test_set, row["id"])
            if len(after) != len(model):
                continue
            labels, got, _ = scoring.note_errors(reference, model)
            owner = {tuple(p): i for i, preds in enumerate(got) for p in preds}
            for old, new in zip(model, after, strict=True):
                if old[2] == new[2] or tuple(old) not in owner:
                    continue
                ref = reference[owner[tuple(old)]]
                was, now = abs(old[2] - ref[2]) < 0.5, abs(new[2] - ref[2]) < 0.5
                if abs(new[2] - old[2]) >= 11.5:
                    kind = "octave jump"
                elif now and not was:
                    kind = "fixed"
                elif was and not now:
                    kind = "broke"
                else:
                    continue
                found[kind].append((test_set, row, old, new, ref, reference, model, after))
    rows = []
    for kind, count in (("fixed", 3), ("broke", 3), ("octave jump", 2)):
        for k in rng.choice(len(found[kind]), size=min(count, len(found[kind])), replace=False):
            test_set, row, old, new, ref, reference, model, after = found[kind][k]
            folder = OUT / "3_pitch_fix" / f"{len(rows) + 1:02d}_{test_set}_{row['id']}_{old[0]:.2f}s"
            start = write_clip(folder, common.PROJECT / row["audio"], old[0],
                               {"label": reference, "model": model, "rule": after})
            rows.append({"check": "3_pitch_fix", "clip": folder.name, "test_set": test_set, "recording": row["id"],
                         "time_in_recording_s": round(old[0], 2),
                         "what_happened": f"{kind}: at {old[0] - start:.2f} s in the clip the model wrote {name(old[2])}, "
                                          f"pYIN changed it to {name(new[2])}, the label says {name(ref[2])}",
                         "listen_for": "Which pitch does the singer really sing there: the model's (model.mid) or "
                                       "pYIN's (rule.mid)? Is the label right, or does the singer sing off the "
                                       "written note?"})
    return rows


def main() -> None:
    rng = np.random.default_rng(SEED)
    rows = border_missed(rng) + delete_short(rng) + pitch_fix(rng)
    for row in rows:
        row["your_answer"] = ""
    common.write_csv(OUT / "answers.csv", rows)
    lines = ["# Clips to listen to", "",
             "Made by `tools/listening_clips.py`. Each clip folder has `singing.wav`, `label.mid`, `model.mid`, "
             "`rule.mid` (checks 2 and 3) and `preview.wav` (singing left, model as tones right). The note to "
             "listen to is at 2.0 s = bar 2 at 120 bpm. Write your answers in `answers.csv`.", ""]
    for check in dict.fromkeys(row["check"] for row in rows):
        lines += [f"## {check}", "", f"Question: {next(r['listen_for'] for r in rows if r['check'] == check)}", "",
                  "| Clip | What happened |", "|---|---|"]
        lines += [f"| `{r['clip']}` | {r['what_happened']} |" for r in rows if r["check"] == check]
        lines.append("")
    (OUT / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"{len(rows)} clips in {common.relative(OUT)}; see README.md and answers.csv there")


if __name__ == "__main__":
    main()
