"""tunes the thresholds of 12_postprocess.py on N20EMv2 valid, then checks each rule on the test sets

--tune   tries a few values of each rule's settings on the 16 validation songs only, scores every try with 06
         and keeps the best COnP. Table: outputs/postprocess/tuning_valid.csv
--check  runs the script on each test set with only the split rule, only onset snapping, both, and the chosen
         settings, scores each
         with 06 and compares the error counts with the full fine-tune left as it is.
         Tables: outputs/postprocess/rule_check.csv and rule_check.md

--tune-extra   the same for the rules added on 11 Dec (other programs, delete, merge, pitch fix), each alone,
               starting from "nothing changed". Table: outputs/postprocess/tuning_valid_extra.csv
--check-extra  runs each of those rules alone, with its best values from --tune-extra, on every test set, for the
               full fine-tune (and the baseline for "other programs"). Tables: outputs/postprocess/rule_check_extra.*
--pitch-agreement  on the notes the model matched one to one: how often its pitch, and the rounded pYIN pitch, agree
               with the label. Table: outputs/postprocess/pitch_agreement.md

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

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
common = importlib.import_module("00_common")
post = common.load_script("12")
scoring = common.load_script("06")

VALID_RUN = "full/valid/step8000"
TEST_RUN = "full"
TRIES = "quick_checks/postprocess_tuning"
TABLES = common.OUTPUTS / "postprocess"
METRICS = ["COn_F1", "COnP_F1", "COnPOff_F1"]
ERRORS = ["correct", "wrong_pitch", "octave_error", "onset_off", "split", "merged", "missed", "extra"]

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
    edits = {key: float(total[key]) for key in ("edits_per_minute", "edits_per_minute_with_lengths") if key in total}
    return {key: float(total[key]) for key in METRICS} | {key: int(total[key]) for key in ERRORS} | edits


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


# the rules added on 11 Dec. Each rule is tuned alone. The first setting's first value changes nothing; that sweep
# moves to the best value that changes something (so the rule always does something), then the other settings are
# swept one at a time from there, the first value winning ties. The rule "helps" only if it ends above doing nothing.
OFF = {"split": False, "snap": False, "other_programs": False, "delete": False, "merge": False, "pitch_fix": False}
EXTRA_SWEEPS = {
    "other_programs": ({}, [("other_programs", [False, True]), ("other_overlap", [False, True])]),
    "delete": ({"delete": True},
               [("delete_short", [0.0, 0.03, 0.05, 0.08, 0.12]),
                ("delete_quiet_db", [0.0, 50.0, 40.0, 30.0]),
                ("delete_voiced", [0.0, 0.1, 0.25, 0.5])]),
    "merge": ({"merge": True, "merge_onset": 0.0},
              [("merge_gap", [-1.0, 0.01, 0.03, 0.05, 0.08, 0.12]),
               ("merge_onset", [0.0, 2.0, 3.0, 5.0])]),
    "pitch_fix": ({"pitch_fix": True, "pitch_fix_voiced": 0.5, "pitch_fix_tuning": True},
                  [("pitch_fix_min", [99.0, 0.5, 0.75, 1.0, 1.5, 2.0]),
                   ("pitch_fix_voiced", [0.5, 0.25, 0.8]),
                   ("pitch_fix_tuning", [True, False])]),
}
# the error each rule is meant to bring down; "missed" for other programs, whose singing notes were dropped by 06
EXTRA_TARGETS = {"other_programs": "missed", "delete": "extra", "merge": "split", "pitch_fix": "wrong_pitch"}
EXTRA_CHOSEN = TABLES / "chosen_extra.json"


def _try(job: tuple[str, dict]) -> dict:
    name, settings = job
    return run(VALID_RUN, f"{TRIES}/{name}", common.VALID_SET, flags(settings))


def tune_extra(jobs: int = 8) -> dict:
    """for each new rule alone: sweep its settings one at a time on valid (the values of a sweep run in parallel)"""
    import json

    precompute(common.VALID_SET, 16)
    rows, chosen = [], {}
    reference = _try(("extra_none", OFF))
    rows.append({"try": "extra_none", "rule": "none", "settings": "{}", **reference})
    print(f"Nothing changed: COnP {reference['COnP_F1']:.4f}", flush=True)
    with multiprocessing.get_context("fork").Pool(jobs) as pool:
        for rule, (start, sweeps) in EXTRA_SWEEPS.items():
            current = OFF | start | {setting: values[0] for setting, values in sweeps}
            best = reference["COnP_F1"]
            print(f"{rule}:", flush=True)
            for number, (setting, values) in enumerate(sweeps):
                tries = [(f"extra_{rule}_{setting}_{i}", current | {setting: value}) for i, value in enumerate(values)]
                results = pool.map(_try, tries)
                for (name, settings), result in zip(tries, results, strict=True):
                    shown = {k: settings[k] for k in dict.fromkeys([*start, *(s for s, _ in sweeps)])
                             if k != rule or k in dict(sweeps)}
                    rows.append({"try": name, "rule": rule, "settings": str(shown), **result})
                    print(f"  {str(shown):100} COnP {result['COnP_F1']:.4f}  {EXTRA_TARGETS[rule]} "
                          f"{result[EXTRA_TARGETS[rule]]:4d}  extra {result['extra']:3d}  merged {result['merged']:4d}  "
                          f"split {result['split']:4d}  wrong_pitch {result['wrong_pitch']:4d}", flush=True)
                conps = [result["COnP_F1"] for result in results]
                if number == 0:
                    pick = 1 + int(np.argmax(conps[1:]))
                else:
                    pick = 0
                    for i, conp in enumerate(conps[1:], start=1):
                        if conp > max(best, conps[0]) + 1e-9 and conp > conps[pick] + 1e-9:
                            pick = i
                current = current | {setting: values[pick]}
                best = conps[pick]
            helps = best > reference["COnP_F1"] + 1e-9
            values = {k: current[k] for k in dict.fromkeys([*start, *(s for s, _ in sweeps)])}
            chosen[rule] = {"helps_on_valid": helps, "COnP_valid": best, "settings": values}
            print(f"  -> COnP {best:.4f} ({'helps' if helps else 'below doing nothing'}); settings: {values}", flush=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    common.write_csv(TABLES / "tuning_valid_extra.csv", rows, list(dict.fromkeys(k for row in rows for k in row)))
    EXTRA_CHOSEN.write_text(json.dumps({"none_COnP_valid": reference["COnP_F1"], **chosen}, indent=2), encoding="utf-8")
    print(f"Saved {common.relative(TABLES / 'tuning_valid_extra.csv')} and {common.relative(EXTRA_CHOSEN)}")
    return chosen


def check_extra(test_sets: list[str]) -> None:
    """each new rule alone with its values from --tune-extra, on every test set, against nothing changed"""
    import json

    chosen = json.loads(EXTRA_CHOSEN.read_text(encoding="utf-8"))
    jobs = []
    for source in ("full", "baseline"):
        for test_set in test_sets:
            if not (common.OUTPUTS / source / test_set / "midi").exists():
                continue
            precompute(test_set, 16)
            jobs.append((source, test_set, "none", f"{TRIES}/{source}_none", OFF))
            for rule in EXTRA_SWEEPS:
                if source == "baseline" and rule != "other_programs":
                    continue
                settings = OFF | {rule: True} | chosen[rule]["settings"]
                jobs.append((source, test_set, rule, f"{source}_post_{rule.removesuffix('_programs')}", settings))
            # the literal to-do item: every predicted note counts as singing, even where it overlaps a singing note
            jobs.append((source, test_set, "other_programs_all", f"{source}_post_other_all",
                         OFF | {"other_programs": True, "other_overlap": True}))
            # the delete rule with its length test only: it needs no audio, so it costs nothing at inference
            if source == "full":
                jobs.append((source, test_set, "delete_short_only", f"{source}_post_delete_short",
                             OFF | {"delete": True, "delete_short": chosen["delete"]["settings"]["delete_short"]}))
    with multiprocessing.get_context("fork").Pool(8) as pool:
        results = pool.map(_check_job, jobs)
    rows, base = [], {}
    for (source, test_set, rule, _, _), result in zip(jobs, results, strict=True):
        if rule == "none":
            base[(source, test_set)] = result
    for (source, test_set, rule, out_run, _), result in zip(jobs, results, strict=True):
        row = {"run": source, "test_set": test_set, "rule": rule, "out_run": out_run, **result}
        if rule != "none":
            none = base[(source, test_set)]
            row["COnP_change"] = result["COnP_F1"] - none["COnP_F1"]
            for key in ERRORS:
                row[f"{key}_change"] = result[key] - none[key]
            target = EXTRA_TARGETS[rule.removesuffix("_all").removesuffix("_short_only")]
            row["new_errors"] = " ".join(f"{k} +{row[k + '_change']}" for k in ERRORS
                                         if k not in (target, "correct") and row[f"{k}_change"] > 0)
        rows.append(row)
    TABLES.mkdir(parents=True, exist_ok=True)
    common.write_csv(TABLES / "rule_check_extra.csv", rows, list(dict.fromkeys(k for row in rows for k in row)))
    head = ["Run", "Test set", "Rule", "COn", "COnP", "COnPOff", *ERRORS, "edits/min", "with lengths"]
    lines = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
    for row in rows:
        cells = [row["run"], row["test_set"], row["rule"]]
        cells += [f"{row[m]:.4f}" + (f" ({row['COnP_change']:+.4f})" if m == "COnP_F1" and "COnP_change" in row else "")
                  for m in METRICS]
        cells += [f"{row[k]}" + (f" ({row[k + '_change']:+d})" if f"{k}_change" in row else "") for k in ERRORS]
        cells += [f"{row['edits_per_minute']:.2f}", f"{row['edits_per_minute_with_lengths']:.2f}"]
        lines.append("| " + " | ".join(cells) + " |")
    settings = "\n".join(f"- `{rule}`: {'helps' if c['helps_on_valid'] else 'never beats doing nothing'} on N20EMv2 "
                          f"valid; settings used here: `{c['settings']}`"
                          for rule, c in chosen.items() if rule in EXTRA_SWEEPS)
    text = ("# The rules added on 11 Dec, one at a time\n\n"
            "Made by `tools/tune_postprocess.py --check-extra`, scored with `06_score.py`. In brackets: the change "
            "against no post-processing (`none`). Targets: other programs -> missed, delete -> extra, merge -> split, "
            "pitch fix -> wrong_pitch. `other_programs` adds the notes written on other instruments only where no "
            "note is kept already; `other_programs_all` adds all of them (every predicted note counts as singing)."
            "\n\n" + settings + "\n\n" + "\n".join(lines) + "\n")
    (TABLES / "rule_check_extra.md").write_text(text, encoding="utf-8")
    print(text)


def _check_job(job: tuple) -> dict:
    source, test_set, _, out_run, settings = job
    return run(source, out_run, test_set, flags(settings))


def pitch_agreement(runs: list[tuple[str, str]]) -> None:
    """on the reference notes the model got exactly one note for (not merged, split or missed): how often the model's
    pitch, the rounded pYIN pitch, and the rounded pYIN pitch with the tuning taken out are within 50 cents of the
    label (06's pitch tolerance), and how often pYIN is right where the model is wrong and the other way round"""
    lines = ["# Model pitch against pYIN pitch, on the notes the model matched one to one", "",
             "Made by `tools/tune_postprocess.py --pitch-agreement`. pYIN pitch: the median over the middle 60% of the "
             "model's note (as in the pitch-fix rule), rounded, with the recording's tuning taken out. Right = within "
             "50 cents of the label, as in 06. Notes with less than half their middle frames voiced are left out.", "",
             "| Run | Test set | Notes | Model right | pYIN right | pYIN right, model wrong (could be fixed) | "
             "Model right, pYIN wrong (could be broken) |", "|---|---|---|---|---|---|---|"]
    for run_name, test_set in runs:
        dataset, _ = common.split_test_set(test_set)
        n = model_ok = pyin_ok = fixable = breakable = 0
        for row in common.read_split(test_set):
            path = common.OUTPUTS / run_name / test_set / "midi" / f"{row['id']}.mid"
            if not path.exists() or not (common.PROJECT / row["audio"]).exists():
                continue
            features, _ = post.load_features(common.PROJECT / row["audio"], post.FEATURES / dataset / f"{row['id']}.npz")
            reference = common.read_notes(common.LABELS / dataset / f"{row['id']}.csv")
            labels, got, _ = scoring.note_errors(reference, scoring.read_prediction(path))
            tuning = post.tuning_of(features)
            for ref, label, preds in zip(reference, labels, got, strict=True):
                if len(preds) != 1 or label[0] in ("merged", "split", "missed"):
                    continue
                sung = post.sung_pitch(features, preds[0][0], preds[0][1], 0.5)
                if np.isnan(sung):
                    continue
                n += 1
                model_right = abs(preds[0][2] - ref[2]) < 0.5
                pyin_right = abs(round(sung - tuning) - ref[2]) < 0.5
                model_ok += model_right
                pyin_ok += pyin_right
                fixable += pyin_right and not model_right
                breakable += model_right and not pyin_right
        if n:
            lines.append(f"| {run_name} | {test_set} | {n} | {model_ok / n:.1%} | {pyin_ok / n:.1%} | "
                         f"{fixable} ({fixable / n:.1%}) | {breakable} ({breakable / n:.1%}) |")
            print(lines[-1], flush=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "pitch_agreement.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {common.relative(TABLES / 'pitch_agreement.md')}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Tune the post-processing on N20EMv2 valid, then check it per rule.")
    parser.add_argument("--tune", action="store_true", help="sweep the thresholds on n20emv2_valid")
    parser.add_argument("--check", action="store_true", help="run split only, snap only and both on the test sets")
    parser.add_argument("--test-sets", nargs="+", default=list(common.TEST_SETS), help="for --check (default: all)")
    parser.add_argument("--tune-extra", action="store_true", help="sweep the rules added on 11 Dec on n20emv2_valid")
    parser.add_argument("--check-extra", action="store_true", help="run each rule added on 11 Dec on the test sets")
    parser.add_argument("--pitch-agreement", action="store_true", help="model pitch against pYIN pitch")
    args = parser.parse_args(argv)
    if not (args.tune or args.check or args.tune_extra or args.check_extra or args.pitch_agreement):
        parser.error("give --tune, --check, --tune-extra, --check-extra or --pitch-agreement")
    if args.tune:
        tune()
    if args.check:
        check(args.test_sets)
    if args.tune_extra:
        tune_extra()
    if args.check_extra:
        check_extra(args.test_sets)
    if args.pitch_agreement:
        pitch_agreement([(VALID_RUN, common.VALID_SET)] + [(TEST_RUN, t) for t in args.test_sets])


if __name__ == "__main__":
    main()
