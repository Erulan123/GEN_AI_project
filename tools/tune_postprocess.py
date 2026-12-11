"""tunes the thresholds of 12_postprocess.py on N20EMv2 valid, then checks each rule on the test sets

--tune   tries a few values of each rule's settings on the 16 validation songs only, scores every try with 06
         and keeps the best COnP. Table: outputs/postprocess/tuning_valid.csv
--check  runs the script on each test set with only the split rule, only onset snapping, both, and the chosen
         settings, scores each
         with 06 and compares the error counts with the full fine-tune left as it is.
         Tables: outputs/postprocess/rule_check.csv and rule_check.md

Every try is written under outputs/quick_checks/ (not tracked); the --check runs go to outputs/full_post_split,
outputs/full_post_snap, outputs/full_post_both, and outputs/full_post with the chosen settings of 12 (the defaults),
which is what `06_score.py --run full_post` scores.
"""

import argparse
import contextlib
import importlib
import io
import multiprocessing
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
common = importlib.import_module("00_common")
post = common.load_script("12")
scoring = common.load_script("06")

VALID_RUN = "full/valid/step8000"
TEST_RUN = "full"
TRIES = "quick_checks/postprocess_tuning"
TABLES = common.OUTPUTS / "postprocess"
METRICS = ["COn_F1", "COnP_F1", "COnPOff_F1"]
ERRORS = ["correct", "wrong_pitch", "onset_off", "split", "merged", "missed", "extra"]

# the first guesses every sweep starts from, so the tuning doesn't depend on the values now written in 12
START = {"min_piece": 0.10, "onset_threshold": 3.0, "dip_db": 6.0, "pitch_jump": 1.0, "pitch_stay": 0.08,
         "pitch_steady": 0.5, "snap_window": 0.05, "snap_threshold": 1.5, "min_note": 0.03}

# what each rule is meant to bring down (06's error names)
TARGETS = {"split": "merged", "snap": "onset_off"}


def _curves(job: tuple[Path, Path]) -> None:
    post.load_features(*job)


def precompute(test_set: str, jobs: int) -> None:
    """computes the pYIN, onset and loudness curves of a whole set in parallel; later runs read them from disk"""
    dataset, _ = common.split_test_set(test_set)
    todo = [(common.PROJECT / row["audio"], post.FEATURES / dataset / f"{row['id']}.npz")
            for row in common.read_split(test_set)]
    todo = [job for job in todo if not job[1].exists() and job[0].exists()]
    if not todo:
        return
    print(f"{test_set}: computing the audio curves of {len(todo)} recordings on {jobs} processes...", flush=True)
    start = time.perf_counter()
    with multiprocessing.get_context("fork").Pool(jobs) as pool:
        for done, _ in enumerate(pool.imap_unordered(_curves, todo), start=1):
            print(f"  {done}/{len(todo)}", end="\r", flush=True)
    print(f"  done in {time.perf_counter() - start:.0f} s")


def run(source: str, out_run: str, test_set: str, options: list[str]) -> dict:
    """post-processes, scores with 06, and returns 06's average/total row"""
    with contextlib.redirect_stdout(io.StringIO()):
        post.main(["--run", source, "--test-set", test_set, "--out-run", out_run, *options])
        scoring.main(["--run", out_run, "--test-set", test_set])
    total = common.average_row(common.OUTPUTS / out_run / test_set / "scores.csv")
    return {key: float(total[key]) for key in METRICS} | {key: int(total[key]) for key in ERRORS}


def flags(settings: dict) -> list[str]:
    options = []
    for name, value in settings.items():
        flag = "--" + name.replace("_", "-")
        if isinstance(value, bool):
            options.append(flag if value else "--no-" + name.replace("_", "-"))
        else:
            options += [flag, str(value)]
    return options


class Tuner:
    def __init__(self):
        self.rows = []

    def score(self, stage: str, settings: dict) -> float:
        name = f"try{len(self.rows):03d}"
        result = run(VALID_RUN, f"{TRIES}/{name}", common.VALID_SET, flags(settings))
        shown = {k: v for k, v in settings.items() if (not isinstance(v, bool) or not v) and START.get(k) != v}
        self.rows.append({"try": name, "stage": stage, "settings": str(shown), **result})
        print(f"  {stage:14} {str(shown):90} COnP {result['COnP_F1']:.4f}  merged {result['merged']:4d}  "
              f"onset_off {result['onset_off']:4d}  split {result['split']:4d}", flush=True)
        return result["COnP_F1"]

    def sweep(self, stage: str, fixed: dict, name: str, values: list) -> tuple[object, float]:
        """tries each value of one setting with the others fixed; the first value (the current default) wins ties"""
        best_value, best = None, -1.0
        for value in values:
            conp = self.score(stage, fixed | {name: value})
            if conp > best + 1e-9:
                best_value, best = value, conp
        return best_value, best


def tune() -> dict:
    precompute(common.VALID_SET, 16)
    tuner = Tuner()
    off = {"split": False, "snap": False}
    print("Nothing changed (the full fine-tune as it is):")
    reference = tuner.score("none", off)

    print("Onset snapping alone:")
    snap = {"split": False, "snap": True} | START
    window, _ = tuner.sweep("snap", snap, "snap_window", [0.05, 0.03, 0.08])
    snap["snap_window"] = window
    threshold, snap_best = tuner.sweep("snap", snap, "snap_threshold", [1.5, 1.0, 2.5, 4.0])
    snap["snap_threshold"] = threshold

    print("Split rule, one cue at a time:")
    split = {"split": True, "snap": False} | START
    cue_best = {}
    cues = {"split_onset": ("onset_threshold", [3.0, 2.0, 5.0, 8.0]),
            "split_dip": ("dip_db", [6.0, 4.0, 10.0, 15.0]),
            "split_pitch": ("pitch_jump", [1.0, 0.75, 1.5, 2.0])}
    for cue, (setting, values) in cues.items():
        alone = split | {other: other == cue for other in cues}
        value, cue_best[cue] = tuner.sweep(cue.removeprefix("split_"), alone, setting, values)
        split[setting] = value
    stay, cue_best["split_pitch"] = tuner.sweep("pitch", split | {c: c == "split_pitch" for c in cues},
                                               "pitch_stay", [0.08, 0.05, 0.15])
    split["pitch_stay"] = stay

    print("Split rule, the cues that help on their own, together:")
    for cue in cues:
        split[cue] = cue_best[cue] > reference
    if any(split[cue] for cue in cues):
        piece, split_best = tuner.sweep("split", split, "min_piece", [0.10, 0.06, 0.15])
        split["min_piece"] = piece
    else:
        split_best = reference

    chosen = {"split": split_best > reference, "snap": snap_best > reference}
    tuned = split | {key: snap[key] for key in ("snap_window", "snap_threshold")}
    chosen |= {key: value for key, value in tuned.items() if key not in ("split", "snap")}
    print("Both rules with the chosen values:")
    tuner.score("chosen", chosen)

    TABLES.mkdir(parents=True, exist_ok=True)
    common.write_csv(TABLES / "tuning_valid.csv", tuner.rows)
    print(f"\nNo post-processing: COnP {reference:.4f}; split rule {split_best:.4f}; onset snapping {snap_best:.4f}")
    print("Chosen settings (write them into Settings in scripts/12_postprocess.py):")
    for key, value in chosen.items():
        print(f"    {key} = {value}")
    print(f"Saved {common.relative(TABLES / 'tuning_valid.csv')}")
    return chosen


VARIANTS = {
    "none": (f"{TRIES}/full_none", ["--no-split", "--no-snap"]),
    "split": ("full_post_split", ["--split", "--no-snap"]),
    "snap": ("full_post_snap", ["--no-split", "--snap"]),
    "both": ("full_post_both", ["--split", "--snap"]),
    "chosen": ("full_post", []),
}


CHOSEN = {rule: getattr(post.Settings(), rule) for rule in ("split", "snap")}


def check(test_sets: list[str]) -> None:
    rows = []
    for test_set in test_sets:
        if not (common.OUTPUTS / TEST_RUN / test_set / "midi").exists():
            print(f"{test_set}: no midi in outputs/{TEST_RUN}/, skipped")
            continue
        try:
            recordings = common.read_split(test_set)
        except FileNotFoundError:
            recordings = []
        if not recordings or not all((common.PROJECT / row["audio"]).exists() for row in recordings):
            print(f"{test_set}: audio not in data/raw/ (run 02-04), skipped")
            continue
        precompute(test_set, 16)
        results = {variant: run(TEST_RUN, out_run, test_set, options) for variant, (out_run, options) in VARIANTS.items()}
        stored = common.average_row(common.OUTPUTS / TEST_RUN / test_set / "scores.csv")
        if abs(float(stored["COnP_F1"]) - results["none"]["COnP_F1"]) > 1e-6:
            print(f"  Warning: outputs/{TEST_RUN}/{test_set}/scores.csv has COnP {float(stored['COnP_F1']):.4f}, "
                  f"a fresh score of the same notes gives {results['none']['COnP_F1']:.4f}")
        print(f"{test_set}:")
        for variant, result in results.items():
            row = {"test_set": test_set, "rules": variant, **result}
            problems = []
            if variant != "none":
                for key in ERRORS:
                    row[f"{key}_change"] = result[key] - results["none"][key]
                rules = {"both": ["split", "snap"], "chosen": [r for r in ("split", "snap") if CHOSEN[r]]}.get(variant, [variant])
                targets = {TARGETS[rule] for rule in rules}
                problems = [key for key in ERRORS if key not in targets | {"correct"} and row[f"{key}_change"] > 0]
                missed_target = [t for t in targets if row[f"{t}_change"] >= 0]
                row["new_errors"] = " ".join(f"{key} +{row[key + '_change']}" for key in problems)
                row["target_not_down"] = " ".join(missed_target)
            rows.append(row)
            print(f"  {variant:6} COnP {result['COnP_F1']:.4f}  " + "  ".join(f"{k} {result[k]}" for k in ERRORS)
                  + (f"   new errors: {row['new_errors']}" if problems else ""), flush=True)

    if not rows:
        return
    TABLES.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    common.write_csv(TABLES / "rule_check.csv", rows, fields)
    write_markdown(rows)
    print(f"Saved {common.relative(TABLES / 'rule_check.csv')} and rule_check.md")


def write_markdown(rows: list[dict]) -> None:
    head = ["Test set", "Rules", "COn", "COnP", "COnPOff", *ERRORS]
    lines = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
    for row in rows:
        cells = [row["test_set"], row["rules"]] + [f"{row[m]:.3f}" for m in METRICS]
        for key in ERRORS:
            change = row.get(f"{key}_change")
            cells.append(f"{row[key]}" + ("" if change is None else f" ({change:+d})"))
        lines.append("| " + " | ".join(cells) + " |")
    text = ("# Post-processing rules, one at a time\n\n"
            f"Source: the full fine-tune (`outputs/{TEST_RUN}/`), scored with `06_score.py`. "
            "In brackets: the change against no post-processing. "
            "The split rule targets `merged`, onset snapping targets `onset_off`.\n\n" + "\n".join(lines) + "\n")
    (TABLES / "rule_check.md").write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Tune the post-processing on N20EMv2 valid, then check it per rule.")
    parser.add_argument("--tune", action="store_true", help="sweep the thresholds on n20emv2_valid")
    parser.add_argument("--check", action="store_true", help="run split only, snap only and both on the test sets")
    parser.add_argument("--test-sets", nargs="+", default=list(common.TEST_SETS), help="for --check (default: all)")
    args = parser.parse_args(argv)
    if not (args.tune or args.check):
        parser.error("give --tune, --check or both")
    if args.tune:
        tune()
    if args.check:
        check(args.test_sets)


if __name__ == "__main__":
    main()
