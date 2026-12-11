"""corrects a run's notes with rules that look at the singing audio (split rule, onset snapping) and saves new midi files

It reads outputs/<run>/<test set>/midi/, and writes outputs/<run>_post/<test set>/midi/ with the same file names,
so `06_score.py --run <run>_post` scores the result without changes. The pYIN pitch curve, the onset-strength curve
and the loudness curve are computed once per recording and kept in data/processed/features/, because pYIN is slow.

Example: python scripts/12_postprocess.py --run full --test-set tonas_test
         python scripts/12_postprocess.py --run full/valid/step8000 --test-set n20emv2_valid --no-snap
"""

import argparse
import importlib
import json
import sys
import time
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path

import numpy as np
import pretty_midi

sys.path.insert(0, str(Path(__file__).resolve().parent))
common = importlib.import_module("00_common")
PROJECT = common.PROJECT

FEATURES = common.DATA / "processed" / "features"
OUTPUT_PROGRAM = 65

SAMPLE_RATE = 22050
HOP = 256
FRAME = 2048
FEATURE_SETTINGS = {"sample_rate": SAMPLE_RATE, "hop": HOP, "frame": FRAME,
                    "fmin_midi": common.SINGING_RANGE[0], "fmax_midi": common.SINGING_RANGE[1]}


@dataclass
class Settings:
    """every setting of the rules, tuned on n20emv2_valid only (tools/tune_postprocess.py --tune,
    table in outputs/postprocess/tuning_valid.csv): each value is the one with the best COnP there.
    A rule or cue that lowered COnP at every value tried is off, but keeps its best value for --snap etc.

    COnP on n20emv2_valid: 0.7352 with nothing changed, 0.7363 with the split rule as tuned.
    The split rule is nevertheless off (team decision, 11 Dec): on every test set it creates about as many split
    notes as it fixes merged ones, and COnP barely moves (-0.0025 to +0.0005). Its tuned values are kept for --split.
    Onset snapping is off: the strongest onset-strength peak falls about 26 ms after the labelled onset and is
    scattered (35% within 25 ms, against 86% for the model's own onsets), so moving onsets to it makes them worse.
    The loudness-dip and pitch cues of the split rule are off: on their own they cut more good notes than they
    fix merged ones (the pitch cue raised the split errors from 103 to between 115 and 820)."""
    split: bool = False
    snap: bool = False
    split_onset: bool = True
    split_dip: bool = False
    split_pitch: bool = False
    min_piece: float = 0.10
    onset_threshold: float = 5.0
    dip_db: float = 15.0
    pitch_jump: float = 2.0
    pitch_stay: float = 0.15
    pitch_steady: float = 0.5
    snap_window: float = 0.03
    snap_threshold: float = 4.0
    min_note: float = 0.03


@dataclass
class Features:
    """the curves of one recording, one value per frame of HOP samples; f0 is in midi numbers, nan when unvoiced"""
    times: np.ndarray
    f0: np.ndarray
    onset_raw: np.ndarray
    loudness: np.ndarray

    def __post_init__(self):
        env = self.onset_raw
        inner = (env[1:-1] >= env[:-2]) & (env[1:-1] > env[2:])
        self.peaks = np.flatnonzero(inner) + 1
        typical = float(np.median(env[self.peaks])) if len(self.peaks) else 0.0
        # the onset strength in units of a typical peak: vibrato ripples are about 1, real attacks several times more
        self.onset = env / max(typical, 1e-9)

    @property
    def frame_seconds(self) -> float:
        return HOP / SAMPLE_RATE

    def frame(self, seconds: float) -> int:
        return int(np.clip(np.round(seconds / self.frame_seconds), 0, len(self.times)))


def compute_features(audio_path: Path) -> Features:
    import librosa

    y, _ = librosa.load(str(audio_path), sr=SAMPLE_RATE, mono=True)
    f0, _, _ = librosa.pyin(y, sr=SAMPLE_RATE, frame_length=FRAME, hop_length=HOP,
                            fmin=librosa.midi_to_hz(FEATURE_SETTINGS["fmin_midi"]),
                            fmax=librosa.midi_to_hz(FEATURE_SETTINGS["fmax_midi"]))
    onset = librosa.onset.onset_strength(y=y, sr=SAMPLE_RATE, hop_length=HOP)
    rms = librosa.feature.rms(y=y, frame_length=FRAME, hop_length=HOP)[0]
    n = min(len(f0), len(onset), len(rms))
    with np.errstate(divide="ignore", invalid="ignore"):
        f0_midi = librosa.hz_to_midi(f0[:n])
    loudness = librosa.amplitude_to_db(rms[:n], ref=np.max)
    times = librosa.frames_to_time(np.arange(n), sr=SAMPLE_RATE, hop_length=HOP)
    return Features(times=times, f0=f0_midi, onset_raw=onset[:n], loudness=loudness)


def load_features(audio_path: Path, cache: Path, recompute: bool = False) -> tuple[Features, bool]:
    """returns the curves and whether they came from the cache"""
    if cache.exists() and not recompute:
        saved = np.load(cache)
        if json.loads(str(saved["settings"])) == FEATURE_SETTINGS:
            return Features(**{field.name: saved[field.name] for field in fields(Features)}), True
    features = compute_features(audio_path)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, settings=json.dumps(FEATURE_SETTINGS), **asdict(features))
    return features, False


def read_midi_notes(path: Path) -> tuple[np.ndarray, int]:
    """the singing notes, and the file's ticks per beat, so the new file can keep the same time grid"""
    midi = pretty_midi.PrettyMIDI(str(path))
    notes = common.clean_notes([[note.start, note.end, note.pitch]
                                for instrument in midi.instruments
                                if not instrument.is_drum and instrument.program in common.SINGING_PROGRAMS
                                for note in instrument.notes])
    return notes, midi.resolution


def write_midi_notes(notes: np.ndarray, path: Path, resolution: int = 480) -> None:
    """at 120 bpm like the model's files; with the source's resolution an unchanged note keeps its exact time
    (pretty_midi's default of 220 ticks would move notes by up to 1 ms, enough to change a few onset matches)"""
    midi = pretty_midi.PrettyMIDI(resolution=resolution, initial_tempo=120.0)
    voice = pretty_midi.Instrument(program=OUTPUT_PROGRAM)
    for onset, offset, pitch in notes:
        voice.notes.append(pretty_midi.Note(velocity=100, pitch=int(pitch), start=float(onset), end=float(offset)))
    midi.instruments.append(voice)
    midi.write(str(path))


# split rule: cut a note where a strong onset appears, the loudness dips, or the pitch moves and stays there.
# A cut is (last frame of the piece before, first frame of the piece after, reason, priority); they differ only
# for a loudness dip, where the quiet stretch becomes a gap between the two notes.

REASONS = ["dip", "onset", "pitch"]


def onset_cuts(features: Features, start: int, end: int, settings: Settings) -> list[tuple]:
    peaks = features.peaks[(features.peaks >= start) & (features.peaks < end)]
    return [(int(i), int(i), "onset", -float(features.onset[i]))
            for i in peaks if features.onset[i] >= settings.onset_threshold]


def dip_cuts(features: Features, start: int, end: int, settings: Settings) -> list[tuple]:
    """each stretch that is dip_db below the note's median loudness and where the sound comes back after"""
    loud = features.loudness[start:end]
    if len(loud) < 3:
        return []
    low = loud < np.median(loud) - settings.dip_db
    cuts, i = [], 0
    while i < len(low):
        if not low[i]:
            i += 1
            continue
        j = i
        while j < len(low) and low[j]:
            j += 1
        if i > 0 and j < len(low):
            cuts.append((start + i, start + j, "dip", 0.0))
        i = j
    return cuts


def pitch_cuts(features: Features, start: int, end: int, settings: Settings) -> list[tuple]:
    """frames where the pYIN pitch moves pitch_jump semitones or more from the current level and stays there"""
    f0 = features.f0[start:end]
    stay = max(2, int(round(settings.pitch_stay / features.frame_seconds)))
    cuts, level, j = [], None, 0
    while j + stay <= len(f0):
        window = f0[j:j + stay]
        voiced = window[~np.isnan(window)]
        steady = len(voiced) >= 0.8 * stay and np.all(np.abs(voiced - np.median(voiced)) <= settings.pitch_steady)
        if not steady:
            j += 1
            continue
        middle = float(np.median(voiced))
        if level is None:
            level = middle
        elif abs(middle - level) >= settings.pitch_jump:
            cuts.append((start + j, start + j, "pitch", 0.0))
            level = middle
            j += stay
            continue
        j += 1
    return cuts


def pieces_of(cuts: list[tuple], start: int, end: int) -> list[tuple[int, int]]:
    starts = [start] + [cut[1] for cut in cuts]
    ends = [cut[0] for cut in cuts] + [end]
    return list(zip(starts, ends, strict=True))


def piece_pitches(features: Features, pieces: list[tuple[int, int]], pitch: float) -> list[float]:
    """the piece whose pYIN pitch is closest to the model's pitch keeps it; the others move by the pYIN difference"""
    medians = []
    for a, b in pieces:
        voiced = features.f0[a:b][~np.isnan(features.f0[a:b])]
        medians.append(float(np.median(voiced)) if len(voiced) >= max(1, (b - a) // 2) else np.nan)
    known = [m for m in medians if not np.isnan(m)]
    if not known:
        return [pitch] * len(medians)
    anchor = min(known, key=lambda m: abs(m - pitch))
    return [pitch if np.isnan(m) else pitch + round(m - anchor) for m in medians]


def split_note(note: np.ndarray, features: Features, settings: Settings) -> tuple[list[list[float]], dict[str, int]]:
    """tries the most reliable cuts first (dips, then the strongest onsets, then pitch moves), and keeps a cut
    only if every piece stays at least min_piece long"""
    onset, offset, pitch = note
    start, end = features.frame(onset), features.frame(offset)
    min_frames = int(round(settings.min_piece / features.frame_seconds))
    candidates = []
    if settings.split_dip:
        candidates += dip_cuts(features, start, end, settings)
    if settings.split_onset:
        candidates += onset_cuts(features, start, end, settings)
    if settings.split_pitch:
        candidates += pitch_cuts(features, start, end, settings)

    kept, reasons = [], dict.fromkeys(REASONS, 0)
    for cut in sorted(candidates, key=lambda cut: (REASONS.index(cut[2]), cut[3], cut[0])):
        trial = sorted(kept + [cut])
        if all(b - a >= min_frames for a, b in pieces_of(trial, start, end)):
            kept = trial
            reasons[cut[2]] += 1
    if not kept:
        return [[onset, offset, pitch]], reasons

    pieces = pieces_of(kept, start, end)
    pitches = piece_pitches(features, pieces, pitch)
    last = len(features.times) - 1
    seconds = [[float(features.times[min(a, last)]), float(features.times[min(b, last)])] for a, b in pieces]
    seconds[0][0], seconds[-1][1] = onset, offset
    return [[a, b, p] for (a, b), p in zip(seconds, pitches, strict=True)], reasons


def split_rule(notes: np.ndarray, features: Features, settings: Settings) -> tuple[np.ndarray, dict[str, int]]:
    out, total = [], dict.fromkeys(REASONS, 0)
    for note in notes:
        pieces, reasons = split_note(note, features, settings)
        out += pieces
        for reason, count in reasons.items():
            total[reason] += count
    return common.clean_notes(out), total


# onset snapping: move each note start to the strongest onset-strength peak within snap_window

def snap_rule(notes: np.ndarray, features: Features, settings: Settings) -> tuple[np.ndarray, list[float]]:
    notes = notes.copy()
    peak_times, peak_strength = features.times[features.peaks], features.onset[features.peaks]
    shifts = []
    for k in range(len(notes)):
        onset, offset = notes[k, 0], notes[k, 1]
        near = (np.abs(peak_times - onset) <= settings.snap_window) & (peak_strength >= settings.snap_threshold)
        if not near.any():
            continue
        new_onset = float(peak_times[near][np.argmax(peak_strength[near])])
        floor = notes[k - 1, 0] + settings.min_note if k > 0 else 0.0
        if new_onset == onset or new_onset > offset - settings.min_note or new_onset < floor:
            continue
        notes[k, 0] = new_onset
        if k > 0 and notes[k - 1, 1] > new_onset:
            notes[k - 1, 1] = new_onset
        shifts.append(new_onset - onset)
    return common.clean_notes(notes), shifts


def postprocess(notes: np.ndarray, features: Features, settings: Settings) -> tuple[np.ndarray, dict]:
    report = {"notes_in": len(notes)}
    if settings.split:
        notes, reasons = split_rule(notes, features, settings)
        report.update({f"cuts_{reason}": count for reason, count in reasons.items()})
    if settings.snap:
        notes, shifts = snap_rule(notes, features, settings)
        report["snapped"] = len(shifts)
        report["mean_abs_shift_s"] = round(float(np.mean(np.abs(shifts))), 4) if shifts else 0.0
    report["notes_out"] = len(notes)
    return notes, report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Correct a run's notes with the split rule and onset snapping.")
    parser.add_argument("--test-set", required=True, help="e.g. n20emv2_test, csd_test2, tonas_test, n20emv2_valid")
    parser.add_argument("--run", default="full", help="folder under outputs/ to read (default: full)")
    parser.add_argument("--out-run", help="folder under outputs/ to write (default: <run>_post)")
    parser.add_argument("--recompute", action="store_true", help="compute the audio curves again, even if saved")
    parser.add_argument("--limit", type=int, help="only the first N recordings, for a quick test")
    defaults = Settings()
    for field in fields(Settings):
        flag = "--" + field.name.replace("_", "-")
        value = getattr(defaults, field.name)
        if isinstance(value, bool):
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=value,
                                help=f"switch this rule on or off (default: {'on' if value else 'off'})")
        else:
            parser.add_argument(flag, type=float, default=value, help=f"default: {value}")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    settings = Settings(**{field.name: getattr(args, field.name) for field in fields(Settings)})
    out_run = args.out_run or f"{args.run}_post"
    dataset, _ = common.split_test_set(args.test_set)
    in_dir = common.OUTPUTS / args.run / args.test_set / "midi"
    out_dir = common.OUTPUTS / out_run / args.test_set
    if not in_dir.exists():
        sys.exit(f"No midi folder at {common.relative(in_dir)}. Run 05 first.")
    (out_dir / "midi").mkdir(parents=True, exist_ok=True)

    recordings = common.read_split(args.test_set)[:args.limit]
    print(f"{args.run} / {args.test_set}: {len(recordings)} recordings -> {common.relative(out_dir)}")
    print("  rules:", ", ".join(f"{name} {'on' if getattr(settings, name) else 'off'}" for name in ("split", "snap")))

    rows, skipped = [], []
    for i, row in enumerate(recordings, start=1):
        midi_path, audio_path = in_dir / f"{row['id']}.mid", PROJECT / row["audio"]
        if not midi_path.exists() or not audio_path.exists():
            skipped.append(row["id"])
            continue
        start = time.perf_counter()
        features, cached = load_features(audio_path, FEATURES / dataset / f"{row['id']}.npz", args.recompute)
        feature_seconds = time.perf_counter() - start

        start = time.perf_counter()
        notes, resolution = read_midi_notes(midi_path)
        notes, report = postprocess(notes, features, settings)
        rule_seconds = time.perf_counter() - start
        write_midi_notes(notes, out_dir / "midi" / f"{row['id']}.mid", resolution)

        rows.append({"id": row["id"], "audio_seconds": round(float(features.times[-1]), 2),
                     "features_cached": cached, "feature_seconds": round(feature_seconds, 3),
                     "rule_seconds": round(rule_seconds, 4), **report})
        changes = ", ".join(f"{key} {value}" for key, value in report.items() if key not in ("notes_in", "notes_out"))
        print(f"  [{i}/{len(recordings)}] {row['id']}: {report['notes_in']} -> {report['notes_out']} notes"
              f"{' (' + changes + ')' if changes else ''}{'' if cached else f', curves {feature_seconds:.1f} s'}")

    if skipped:
        print(f"Warning: no midi or no audio for {len(skipped)} recordings (e.g. {skipped[:3]}). Skipped.")
    if not rows:
        print("Nothing to correct.")
        return

    common.write_csv(out_dir / "postprocess.csv", rows)
    computed = [row for row in rows if not row["features_cached"]]
    audio_minutes = sum(row["audio_seconds"] for row in rows) / 60
    info = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "source_run": args.run,
        "test_set": args.test_set,
        "recordings": len(rows),
        "settings": asdict(settings),
        "feature_settings": FEATURE_SETTINGS,
        "notes_in": sum(row["notes_in"] for row in rows),
        "notes_out": sum(row["notes_out"] for row in rows),
        "total_audio_minutes": round(audio_minutes, 2),
        "rule_seconds_per_minute_of_audio": round(sum(row["rule_seconds"] for row in rows) / audio_minutes, 4),
        "curve_seconds_per_minute_of_audio": (
            round(sum(row["feature_seconds"] for row in computed)
                  / (sum(row["audio_seconds"] for row in computed) / 60), 2) if computed else None),
    }
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"Done: {info['notes_in']} -> {info['notes_out']} notes. Score it with: "
          f"python scripts/06_score.py --run {out_run} --test-set {args.test_set}")


if __name__ == "__main__":
    main()
