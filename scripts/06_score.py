"""compares the model's notes with the labels (COn, COnP, COnPOff) and counts each type of error"""

import argparse
import importlib
import sys
from pathlib import Path

import mir_eval
import numpy as np
import pretty_midi

sys.path.insert(0, str(Path(__file__).resolve().parent))
common = importlib.import_module("00_common")
PROJECT, LABELS = common.PROJECT, common.LABELS


read_labels = common.read_notes


def read_prediction(path: Path) -> np.ndarray:
    if path.suffix == ".csv":
        return common.read_notes(path)
    midi = pretty_midi.PrettyMIDI(str(path))
    return common.clean_notes([[note.start, note.end, note.pitch]
                               for instrument in midi.instruments
                               if not instrument.is_drum and instrument.program in common.SINGING_PROGRAMS
                               for note in instrument.notes])


ONSET_TOLERANCE = 0.05
PITCH_TOLERANCE = 50.0
OFFSET_RATIO = 0.2
OFFSET_MIN = 0.05


def score(reference: np.ndarray, prediction: np.ndarray) -> dict[str, tuple[float, float, float]]:
    ref_intervals, pred_intervals = reference[:, :2], prediction[:, :2]
    ref_hz = mir_eval.util.midi_to_hz(reference[:, 2])
    pred_hz = mir_eval.util.midi_to_hz(prediction[:, 2])

    con = mir_eval.transcription.onset_precision_recall_f1(
        ref_intervals, pred_intervals, onset_tolerance=ONSET_TOLERANCE)
    conp = mir_eval.transcription.precision_recall_f1_overlap(
        ref_intervals, ref_hz, pred_intervals, pred_hz, onset_tolerance=ONSET_TOLERANCE,
        pitch_tolerance=PITCH_TOLERANCE, offset_ratio=None)[:3]
    conpoff = mir_eval.transcription.precision_recall_f1_overlap(
        ref_intervals, ref_hz, pred_intervals, pred_hz, onset_tolerance=ONSET_TOLERANCE,
        pitch_tolerance=PITCH_TOLERANCE, offset_ratio=OFFSET_RATIO, offset_min_tolerance=OFFSET_MIN)[:3]
    return {"COn": con, "COnP": conp, "COnPOff": conpoff}


ERROR_TYPES = ["correct", "wrong_pitch", "octave_error", "onset_off", "split", "merged", "missed", "extra"]
COVER_SHARE = 0.5


def overlap(a: np.ndarray, b: np.ndarray) -> float:
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def count_errors(reference: np.ndarray, prediction: np.ndarray) -> dict[str, int]:
    counts = dict.fromkeys(ERROR_TYPES, 0)
    belongs_to = {i: [] for i in range(len(reference))}
    merged = set()

    for pred in prediction:
        overlaps = [overlap(pred, ref) for ref in reference]
        if not overlaps or max(overlaps) == 0:
            counts["extra"] += 1
            continue
        belongs_to[int(np.argmax(overlaps))].append(pred)
        covered = [i for i, ref in enumerate(reference) if overlaps[i] > COVER_SHARE * (ref[1] - ref[0])]
        if len(covered) >= 2:
            merged.update(covered)

    for i, ref in enumerate(reference):
        preds = belongs_to[i]
        if i in merged:
            counts["merged"] += 1
        elif not preds:
            counts["missed"] += 1
        elif len(preds) >= 2:
            counts["split"] += 1
        else:
            semitones = preds[0][2] - ref[2]
            octaves = round(semitones / 12)
            pitch_wrong = abs(semitones) >= PITCH_TOLERANCE / 100
            onset_wrong = abs(preds[0][0] - ref[0]) > ONSET_TOLERANCE
            if pitch_wrong and octaves != 0 and abs(semitones - 12 * octaves) < PITCH_TOLERANCE / 100:
                counts["octave_error"] += 1
            elif pitch_wrong:
                counts["wrong_pitch"] += 1
            if onset_wrong:
                counts["onset_off"] += 1
            if not pitch_wrong and not onset_wrong:
                counts["correct"] += 1
    return counts


SHIFTS = np.round(np.arange(-0.30, 0.31, 0.01), 2)
SHIFT_WARNING = 0.1


def best_shift(reference: np.ndarray, prediction: np.ndarray) -> float:
    if len(prediction) == 0 or len(reference) == 0:
        return 0.0
    f1s = []
    for shift in SHIFTS:
        shifted = prediction + [shift, shift, 0]
        shifted = shifted[shifted[:, 0] >= 0]
        f1s.append(mir_eval.transcription.onset_precision_recall_f1(
            reference[:, :2], shifted[:, :2], onset_tolerance=ONSET_TOLERANCE)[2])
    best = SHIFTS[np.isclose(f1s, max(f1s))]
    return round(float(np.median(best)), 2)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Score a transcription run on a test set.")
    parser.add_argument("--test-set", required=True, help="e.g. n20emv2_test, csd_test2, csd_test3, tonas_test")
    parser.add_argument("--run", default="baseline", help="folder under outputs/ (default: baseline)")
    args = parser.parse_args(argv)

    dataset, _ = common.split_test_set(args.test_set)
    run_dir = common.OUTPUTS / args.run / args.test_set
    ids = [row["id"] for row in common.read_split(args.test_set)]

    folder, suffix = ("midi", ".mid") if (run_dir / "midi").exists() else ("notes", ".csv")
    missing = [i for i in ids if not (run_dir / folder / f"{i}{suffix}").exists()]
    if missing:
        print(f"Warning: no prediction for {len(missing)} of {len(ids)} recordings (e.g. {missing[:3]}). Skipped.")

    rows = []
    for recording_id in ids:
        if recording_id in missing:
            continue
        reference = common.read_notes(LABELS / dataset / f"{recording_id}.csv")
        prediction = read_prediction(run_dir / folder / f"{recording_id}{suffix}")

        row = {"song": recording_id, "reference_notes": len(reference), "predicted_notes": len(prediction)}
        for metric, (precision, recall, f1) in score(reference, prediction).items():
            row.update({f"{metric}_P": precision, f"{metric}_R": recall, f"{metric}_F1": f1})
        row.update(count_errors(reference, prediction))
        row["best_shift_s"] = best_shift(reference, prediction)
        rows.append(row)

    if not rows:
        print("Nothing to score.")
        return

    total = {"song": "AVERAGE / TOTAL"}
    for column in list(rows[0])[1:]:
        values = [row[column] for row in rows]
        if column in ERROR_TYPES or column.endswith("_notes"):
            total[column] = int(np.sum(values))
        elif column == "best_shift_s":
            total[column] = ""
        else:
            total[column] = float(np.mean(values))

    out = run_dir / "scores.csv"
    common.write_csv(out, rows + [total])

    print(f"{args.run} / {args.test_set}: {len(rows)} recordings")
    for metric in ("COn", "COnP", "COnPOff"):
        print(f"  {metric:8} F1 = {total[f'{metric}_F1']:.3f}")
    print("  Errors:", ", ".join(f"{name} {total[name]}" for name in ERROR_TYPES))
    for row in rows:
        if abs(row["best_shift_s"]) > SHIFT_WARNING:
            print(f"  Check the labels of {row['song']}: they line up best with a {row['best_shift_s']:+.2f} s shift")
    print(f"Saved {out.relative_to(PROJECT).as_posix()}")


if __name__ == "__main__":
    main()
