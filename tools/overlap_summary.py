"""compares the normal, half-piece-shifted and joined runs (scripts/13_overlap.py): COnP, missed notes, and how often a
note that starts just before a piece border is missed

Needs scripts/06_score.py run on each run and test set, and
python tools/piece_borders.py --runs <runs> --out-name piece_borders_overlap.
Table: outputs/error_analysis/overlap.md
Example: python tools/overlap_summary.py --runs full full_local full_shift full_overlap
"""

import argparse
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
common = importlib.import_module("00_common")

OUT = common.OUTPUTS / "error_analysis"
NEAR = "0-50 ms"


def border_rows(name: str) -> list[dict]:
    path = OUT / f"{name}.csv"
    if not path.exists():
        sys.exit(f"{common.relative(path)} is missing: run tools/piece_borders.py --out-name {name} first")
    return [row for row in common.read_csv(path) if row["check"] == "missed, crossing notes by start before the border"]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare the normal, shifted and joined runs.")
    parser.add_argument("--runs", nargs="+", default=["full", "full_local", "full_shift", "full_overlap"])
    parser.add_argument("--borders", default="piece_borders_overlap", help="name of the piece_borders table")
    parser.add_argument("--test-sets", nargs="+", default=list(common.TEST_SETS))
    args = parser.parse_args(argv)

    borders = border_rows(args.borders)
    lines = ["# Overlapping pieces: normal run, run shifted by half a piece, and the two joined", "",
             "Made by `tools/overlap_summary.py`. `full_shift`: `05_transcribe.py --shift 1.024`, so its piece borders",
             "fall in the middle of the normal pieces. `full_overlap`: `scripts/13_overlap.py`, each note from the normal",
             "run if it starts at least 0.512 s from a normal border, else from the shifted run. The borders below are",
             "always the normal run's borders (k x 2.048 s), the ones where the misses were found.", "",
             "## COnP F1 by test set", "", "| Test set | " + " | ".join(args.runs) + " |",
             "|---|" + "---|" * len(args.runs)]
    totals = {run: {"missed": 0, "reference": 0, "conp": []} for run in args.runs}
    for test_set in args.test_sets:
        cells = []
        for run in args.runs:
            scores = common.OUTPUTS / run / test_set / "scores.csv"
            if not scores.exists():
                cells.append("")
                continue
            average = common.average_row(scores)
            cells.append(f"{float(average['COnP_F1']):.3f}")
            totals[run]["missed"] += int(average["missed"])
            totals[run]["reference"] += int(average["reference_notes"])
            totals[run]["conp"].append(float(average["COnP_F1"]))
        lines.append(f"| {test_set} | " + " | ".join(cells) + " |")
    lines.append("| mean of the sets | " + " | ".join(
        f"{sum(totals[run]['conp']) / len(totals[run]['conp']):.3f}" if totals[run]["conp"] else "" for run in args.runs) + " |")

    lines += ["", "## Missed notes", "",
              "Near a border: reference notes that cross a normal border and start less than 50 ms before it.", "",
              "| Run | Missed, all notes | Missed near a border | Missed inside one piece |", "|---|---|---|---|"]
    for run in args.runs:
        near = [row for row in borders if row["run"] == run and row["bin"] == NEAR]
        n, k = sum(int(row["notes_in"]) for row in near), sum(int(row["errors_in"]) for row in near)
        inside = [float(row["rate_out"]) for row in near]
        total = totals[run]
        missed_all = (f"{total['missed']} of {total['reference']} ({total['missed'] / total['reference']:.1%})"
                      if total["reference"] else "")
        near_cell = f"{k} of {n} ({k / n:.1%})" if n else ""
        inside_cell = f"{sum(inside) / len(inside):.1%} (mean of the sets)" if inside else ""
        lines.append(f"| {run} | {missed_all} | {near_cell} | {inside_cell} |")

    lines += ["", "## Missed, notes crossing a normal border, by how long before the border they start", "",
              "| Starts before the border | " + " | ".join(args.runs) + " |", "|---|" + "---|" * len(args.runs)]
    for label in dict.fromkeys(row["bin"] for row in borders):
        cells = []
        for run in args.runs:
            group = [row for row in borders if row["run"] == run and row["bin"] == label]
            n, k = sum(int(row["notes_in"]) for row in group), sum(int(row["errors_in"]) for row in group)
            cells.append(f"{k / n:.1%} ({k}/{n})" if n else "")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "overlap.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved {common.relative(OUT / 'overlap.md')}")


if __name__ == "__main__":
    main()
