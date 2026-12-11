"""counts which instruments a model wrote notes on, over all the runs in outputs/"""

import argparse
import importlib
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
common = importlib.import_module("00_common")


def count(timing_csv: Path) -> Counter:
    notes = Counter()
    for row in common.read_csv(timing_csv):
        for item in row["instruments"].split():
            program, number = item.split(":")
            notes[int(program)] += int(number)
    return notes


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Count the notes per instrument in 05's outputs.")
    parser.add_argument("--runs", nargs="+", default=["baseline", "lora4", "lora16", "decoder", "full"])
    args = parser.parse_args(argv)

    print(f"{'run / test set':32s} {'notes':>7s} {'100':>7s} {'101':>5s} {'other':>6s}")
    totals = Counter()
    for run in args.runs:
        for timing_csv in sorted((common.OUTPUTS / run).glob("*/timing.csv")):
            notes = count(timing_csv)
            row = {"notes": sum(notes.values()), "100": notes[100], "101": notes[101]}
            row["other"] = row["notes"] - row["100"] - row["101"]
            totals.update(row)
            print(f"{run + ' / ' + timing_csv.parent.name:32s} {row['notes']:7d} {row['100']:7d} "
                  f"{row['101']:5d} {row['other']:6d}")
    if totals["notes"]:
        print(f"{'all':32s} {totals['notes']:7d} {totals['100']:7d} {totals['101']:5d} {totals['other']:6d}")
        print(f"\nProgram 101 (lost by 06): {totals['101'] / totals['notes']:.2%} of the notes; "
              f"other instruments (not scored): {totals['other'] / totals['notes']:.2%}")


if __name__ == "__main__":
    main()
