"""checks whether the model's errors pile up at the borders of the 2.048 s pieces it cuts the audio into

YourMT3+ cuts each recording into pieces of 32767 samples at 16 kHz (2.048 s, no overlap; 05_transcribe.py) and
transcribes each piece on its own; a note that crosses a border has to be carried over with a "tie" token. If that
cutting causes errors, the errors should sit closer to a border than chance.

For every reference note it takes the error type from 06 and the distance from the note's start to the nearest piece
border. Two comparisons:

1. start near a border: among the reference notes that start within W of a border (W = 50 ms, the onset
   tolerance, and 100 ms), how many have their start off, against the notes that start farther away.
   By chance, 2W / 2.048 s of the notes start that close (4.9% for 50 ms, 9.8% for 100 ms).
2. note crossing a border: how often a note that crosses a border is split, merged or missed, against one that
   lies inside a single piece. Long notes cross borders more often and are also merged more, so the same comparison
   is also made within groups of similar length.

It also looks at the predicted starts: if the model put note starts on the border itself (the first frame of a
piece), there would be a spike of predicted starts in the first 10 ms of the pieces.
The start of the recording (0 s) is not counted as a border, because nothing is cut there.

Tables: outputs/error_analysis/piece_borders.csv and piece_borders.md.
Example: python tools/piece_borders.py
         python tools/piece_borders.py --runs full full_shift full_overlap --out-name piece_borders_overlap
         python tools/piece_borders.py --runs full --test-sets csd_test2
"""

import argparse
import importlib
import sys
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
common = importlib.import_module("00_common")
scoring = common.load_script("06")

PIECE = 32767 / 16000
WINDOWS = (0.05, 0.10)
FIRST_FRAMES = 0.01
BEFORE_BORDER = (0.0, 0.05, 0.1, 0.25, 0.5, 1.0, np.inf)
LENGTH_GROUPS = (0.0, 0.25, 0.5, 1.0, np.inf)
OUT = common.OUTPUTS / "error_analysis"


def border_distance(times: np.ndarray) -> np.ndarray:
    """seconds to the nearest piece border, at PIECE, 2 PIECE, ...; the start of the recording is not a cut"""
    nearest = np.maximum(np.round(times / PIECE), 1)
    return np.abs(times - nearest * PIECE)


def crosses_border(notes: np.ndarray) -> np.ndarray:
    return np.floor(notes[:, 0] / PIECE) != np.floor(notes[:, 1] / PIECE)


def collect(run: str, test_set: str) -> dict | None:
    """one entry per reference note: distance to a border, whether it crosses one, its length, its error types"""
    dataset, _ = common.split_test_set(test_set)
    midi_dir = common.OUTPUTS / run / test_set / "midi"
    if not midi_dir.exists():
        return None
    distance, crossing, length, before, errors, predicted_phase = [], [], [], [], [], []
    for row in common.read_split(test_set):
        path = midi_dir / f"{row['id']}.mid"
        if not path.exists():
            continue
        reference = common.read_notes(common.LABELS / dataset / f"{row['id']}.csv")
        prediction = scoring.read_prediction(path)
        labels, _, _ = scoring.note_errors(reference, prediction)
        distance.append(border_distance(reference[:, 0]))
        crossing.append(crosses_border(reference))
        length.append(reference[:, 1] - reference[:, 0])
        before.append(np.ceil(reference[:, 0] / PIECE) * PIECE - reference[:, 0])
        errors += labels
        later = prediction[prediction[:, 0] >= PIECE, 0]
        predicted_phase.append(np.mod(later, PIECE))
    if not errors:
        return None
    return {"distance": np.concatenate(distance), "crossing": np.concatenate(crossing),
            "length": np.concatenate(length), "before": np.concatenate(before), "errors": errors,
            "predicted_phase": np.concatenate(predicted_phase)}


def rate(mask: np.ndarray, has: np.ndarray) -> tuple[int, int, float]:
    n, k = int(mask.sum()), int((mask & has).sum())
    return n, k, k / n if n else float("nan")


def compare(group: np.ndarray, has: np.ndarray) -> dict:
    """error rate inside the group and outside it, their ratio, and Fisher's exact test (two-sided)"""
    n_in, k_in, rate_in = rate(group, has)
    n_out, k_out, rate_out = rate(~group, has)
    p = fisher_exact([[k_in, n_in - k_in], [k_out, n_out - k_out]])[1] if n_in and n_out else float("nan")
    return {"notes_in": n_in, "errors_in": k_in, "rate_in": rate_in, "notes_out": n_out, "errors_out": k_out,
            "rate_out": rate_out, "ratio": rate_in / rate_out if rate_out else float("nan"), "p": p}


def length_adjusted(crossing: np.ndarray, has: np.ndarray, length: np.ndarray) -> float:
    """the ratio of the error rate for crossing / not crossing notes, pooled over groups of similar length
    (Mantel-Haenszel risk ratio), so that long notes being merged more often doesn't count as a border effect"""
    top, bottom = 0.0, 0.0
    for low, high in zip(LENGTH_GROUPS[:-1], LENGTH_GROUPS[1:], strict=True):
        group = (length >= low) & (length < high)
        n1, n0 = int((group & crossing).sum()), int((group & ~crossing).sum())
        if not n1 or not n0:
            continue
        a, c = int((group & crossing & has).sum()), int((group & ~crossing & has).sum())
        top += a * n0 / (n1 + n0)
        bottom += c * n1 / (n1 + n0)
    return top / bottom if bottom else float("nan")


def analyse(run: str, test_set: str, notes: dict) -> list[dict]:
    has = {name: np.array([name in note for note in notes["errors"]]) for name in scoring.ERROR_TYPES[1:-1]}
    rows = []
    for window in WINDOWS:
        near = notes["distance"] <= window
        rows.append({"run": run, "test_set": test_set, "check": f"start within {window * 1000:.0f} ms of a border",
                     "error": "onset_off", "chance_share": 2 * window / PIECE,
                     "share_of_notes": near.mean(), **compare(near, has["onset_off"])})
    for name in ("split", "merged", "missed"):
        row = {"run": run, "test_set": test_set, "check": "note crosses a border", "error": name,
               "share_of_notes": notes["crossing"].mean(), **compare(notes["crossing"], has[name]),
               "ratio_same_length": length_adjusted(notes["crossing"], has[name], notes["length"])}
        # errors on crossing notes beyond what the rate inside one piece would give, and their share of all errors
        row["excess_errors"] = row["errors_in"] - row["notes_in"] * row["rate_out"]
        total = row["errors_in"] + row["errors_out"]
        row["excess_share_of_type"] = row["excess_errors"] / total if total else float("nan")
        rows.append(row)
    crossing = notes["crossing"]
    for low, high in zip(BEFORE_BORDER[:-1], BEFORE_BORDER[1:], strict=True):
        group = crossing & (notes["before"] >= low) & (notes["before"] < high)
        n, k, missed_rate = rate(group, has["missed"])
        rows.append({"run": run, "test_set": test_set, "check": "missed, crossing notes by start before the border",
                     "error": "missed", "bin": f"{low * 1000:.0f}-{high * 1000:.0f} ms" if np.isfinite(high)
                     else f"> {low * 1000:.0f} ms", "notes_in": n, "errors_in": k, "rate_in": missed_rate,
                     "rate_out": rate(~crossing, has["missed"])[2]})
    first = notes["predicted_phase"] < FIRST_FRAMES
    rows.append({"run": run, "test_set": test_set, "check": f"predicted starts in the first {FIRST_FRAMES * 1000:.0f} ms "
                 "of a piece", "error": "", "chance_share": FIRST_FRAMES / PIECE, "share_of_notes": first.mean(),
                 "notes_in": int(first.sum()), "notes_out": int((~first).sum())})
    return rows


def write_markdown(rows: list[dict], path: Path) -> None:
    def pct(x):
        return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f}%"

    def num(x, digits=2):
        return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{digits}f}"

    def p_value(x):
        return "" if x is None or np.isnan(x) else ("< 0.001" if x < 0.001 else f"{x:.3f}")

    lines = ["# Errors at the borders of the 2.048 s pieces", "",
             "Made by `tools/piece_borders.py`. Pieces are 32767 samples at 16 kHz = 2.048 s, with no overlap.",
             "Rate in / out: the share of reference notes with that error near the border (or crossing it) and away",
             "from it. Ratio > 1 means the error is more common at the borders. p: Fisher's exact test, two-sided,",
             "not corrected for the many tests. Same-length ratio: the crossing ratio within groups of similar note",
             "length (< 0.25, 0.25-0.5, 0.5-1, > 1 s), because long notes both cross more borders and get merged more.",
             "", "## 1. Note starts near a border", "",
             "| Run | Test set | Window | Notes near (chance) | Start off near | Start off away | Ratio | p |",
             "|---|---|---|---|---|---|---|---|"]
    for row in rows:
        if row["error"] == "onset_off":
            window = row["check"].split()[2] + " ms"
            lines.append(f"| {row['run']} | {row['test_set']} | {window} | {pct(row['share_of_notes'])} "
                         f"({pct(row['chance_share'])}) | {pct(row['rate_in'])} ({row['errors_in']}/{row['notes_in']}) | "
                         f"{pct(row['rate_out'])} | {num(row['ratio'])} | {p_value(row['p'])} |")
    lines += ["", "## 2. Notes that cross a border", "",
              "| Run | Test set | Error | Notes crossing | Rate crossing | Rate inside one piece | Ratio | "
              "Same-length ratio | p | Extra errors (share of all of that type) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for row in rows:
        if row["check"] == "note crosses a border":
            lines.append(f"| {row['run']} | {row['test_set']} | {row['error']} | {pct(row['share_of_notes'])} | "
                         f"{pct(row['rate_in'])} ({row['errors_in']}) | {pct(row['rate_out'])} | {num(row['ratio'])} | "
                         f"{num(row['ratio_same_length'])} | {p_value(row['p'])} | "
                         f"{row['excess_errors']:.0f} ({pct(row['excess_share_of_type'])}) |")
    lines += ["", f"## 3. Predicted starts in the first {FIRST_FRAMES * 1000:.0f} ms of a piece", "",
              "| Run | Test set | Share of predicted starts | Chance |", "|---|---|---|---|"]
    for row in rows:
        if row["check"].startswith("predicted"):
            lines.append(f"| {row['run']} | {row['test_set']} | {pct(row['share_of_notes'])} ({row['notes_in']}) | "
                         f"{pct(row['chance_share'])} |")
    lines += ["", "## 4. Missed notes that cross a border, by how long before the border they start", "",
              "All test sets together. A note that starts just before a border is barely in the first piece, and "
              "starts before the second one.", "",
              "| Run | Starts before the border | Notes | Missed | Missed, notes inside one piece |", "|---|---|---|---|---|"]
    for run in dict.fromkeys(row["run"] for row in rows):
        group = [row for row in rows if row["run"] == run and row["check"].startswith("missed, crossing")]
        inside = [row for row in rows if row["run"] == run and row["check"] == "note crosses a border"
                  and row["error"] == "missed"]
        inside_rate = sum(row["errors_out"] for row in inside) / max(1, sum(row["notes_out"] for row in inside))
        for label in dict.fromkeys(row["bin"] for row in group):
            n = sum(row["notes_in"] for row in group if row["bin"] == label)
            k = sum(row["errors_in"] for row in group if row["bin"] == label)
            lines.append(f"| {run} | {label} | {n} | {pct(k / n if n else float('nan'))} ({k}) | {pct(inside_rate)} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Check whether errors pile up at the 2.048 s piece borders.")
    parser.add_argument("--runs", nargs="+", default=["baseline", "decoder", "full"])
    parser.add_argument("--test-sets", nargs="+", default=list(common.TEST_SETS))
    parser.add_argument("--out-name", default="piece_borders",
                        help="file name (no extension) under outputs/error_analysis/ (default: piece_borders)")
    args = parser.parse_args(argv)

    rows = []
    for run in args.runs:
        for test_set in args.test_sets:
            notes = collect(run, test_set)
            if notes is None:
                print(f"{run} / {test_set}: no midi, skipped")
                continue
            new = analyse(run, test_set, notes)
            rows += new
            near = new[0]
            print(f"{run:9} {test_set:15} start off within 50 ms of a border {near['rate_in']:.1%}, "
                  f"away {near['rate_out']:.1%} (ratio {near['ratio']:.2f}, p {near['p']:.3f})")
    if not rows:
        return
    OUT.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    common.write_csv(OUT / f"{args.out_name}.csv", rows, fields)
    write_markdown(rows, OUT / f"{args.out_name}.md")
    print(f"Saved {common.relative(OUT / args.out_name)}.csv and .md")


if __name__ == "__main__":
    main()
