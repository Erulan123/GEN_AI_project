"""sums up "how many corrections a user needs per minute of audio" (06's edits_per_minute) for every system and
post-processing rule, with 95% confidence intervals and paired tests

Reads the scores.csv files that 06_score.py wrote (run 06 again on a run that predates the edits columns).
1. Edits per minute of audio for each model on each test set, without and with the note lengths, with a 95%
   bootstrap confidence interval (recordings resampled, all edits / all minutes in each resample).
2. Where those edits go: the share of the full fine-tune's edits that each error type costs.
3. Each post-processing rule against the full fine-tune left as it is: the change in COnP and in edits per minute,
   with a paired Wilcoxon test over the recordings, Holm-corrected within each test set and measure.

Tables: outputs/final/edits_per_minute.csv and .md, outputs/postprocess/rule_significance.csv and .md.
Example: python tools/edits_summary.py
"""

import importlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
common = importlib.import_module("00_common")
statistics = common.load_script("11")
scoring = common.load_script("06")

SYSTEMS = {"basic_pitch": "Basic Pitch", "baseline": "baseline", "lora4": "LoRA rank 4", "lora16": "LoRA rank 16",
           "decoder": "decoder only", "full": "full fine-tune"}
RULES = {"full_post_split": "split rule", "full_post_snap": "onset snapping", "full_post_delete": "delete fake notes",
         "full_post_delete_short": "delete notes < 50 ms only",
         "full_post_merge": "merge rule", "full_post_pitch_fix": "pYIN pitch check",
         "full_post_other": "other instruments, gaps only", "full_post_other_all": "every note counts as singing"}
SHORT = {"n20emv2_test": "1. N20EMv2", "csd_test2": "2. CSD English", "csd_test3": "3. CSD Korean",
         "tonas_test": "4. TONAS", "opencpop_test": "Opencpop", "ismir2014_test": "ISMIR2014"}


def recordings(run: str, test_set: str) -> list[dict] | None:
    path = common.OUTPUTS / run / test_set / "scores.csv"
    if not path.exists():
        return None
    rows = common.recording_rows(path)
    if not rows or "edits" not in rows[0]:
        print(f"  {run}/{test_set}: no edits column, run 06 again on it")
        return None
    return rows


def pooled_ci(edits: np.ndarray, minutes: np.ndarray) -> tuple[float, float]:
    """95% bootstrap interval of sum(edits) / sum(minutes), resampling recordings (same seed and count as 11)"""
    rng = np.random.default_rng(statistics.SEED)
    picks = rng.integers(0, len(edits), size=(statistics.RESAMPLES, len(edits)))
    rates = edits[picks].sum(axis=1) / minutes[picks].sum(axis=1)
    low, high = np.percentile(rates, [2.5, 97.5])
    return float(low), float(high)


def edits_table() -> list[dict]:
    rows = []
    for test_set in common.TEST_SETS:
        for run in SYSTEMS:
            songs = recordings(run, test_set)
            if not songs:
                continue
            minutes = np.array([float(s["audio_minutes"]) for s in songs])
            edits = np.array([float(s["edits"]) for s in songs])
            with_lengths = edits + np.array([float(s["length_edits"]) for s in songs])
            low, high = pooled_ci(edits, minutes)
            low_l, high_l = pooled_ci(with_lengths, minutes)
            rows.append({"test_set": test_set, "system": run, "recordings": len(songs),
                         "audio_minutes": round(minutes.sum(), 2),
                         "edits_per_minute": round(edits.sum() / minutes.sum(), 2),
                         "ci_low": round(low, 2), "ci_high": round(high, 2),
                         "edits_per_minute_with_lengths": round(with_lengths.sum() / minutes.sum(), 2),
                         "with_lengths_ci_low": round(low_l, 2), "with_lengths_ci_high": round(high_l, 2),
                         "edits_per_reference_note": round(edits.sum() / sum(int(s["reference_notes"]) for s in songs), 3)})
    return rows


def where_edits_go(run: str = "full") -> list[dict]:
    """the edits of each error type; a split note costs one edit per piece, so its share is what is left over"""
    rows = []
    for test_set in common.TEST_SETS:
        path = common.OUTPUTS / run / test_set / "scores.csv"
        if not path.exists():
            continue
        total = common.average_row(path)
        if "edits" not in total:
            continue
        edits = int(total["edits"])
        shares = {name: int(total[name]) * weight for name, weight in scoring.EDITS.items() if weight}
        shares["split"] = edits - sum(shares.values())
        rows.append({"run": run, "test_set": test_set, "edits": edits, "length_edits": int(total["length_edits"]),
                     **{f"{name}_share": round(count / edits, 3) for name, count in shares.items()}})
    return rows


def rule_tests() -> list[dict]:
    rows = []
    for test_set in common.TEST_SETS:
        reference = recordings("full", test_set)
        if not reference:
            continue
        for measure in ("COnP_F1", "edits_per_minute"):
            family = []
            for run, name in RULES.items():
                songs = recordings(run, test_set)
                if not songs:
                    continue
                if [s["song"] for s in songs] != [s["song"] for s in reference]:
                    sys.exit(f"{run}/{test_set}: not the same recordings as full")
                a = np.array([float(s[measure]) for s in songs])
                b = np.array([float(s[measure]) for s in reference])
                family.append({"test_set": test_set, "measure": measure, "rule": name, "run": run, "n": len(a),
                               "mean_change": round(float((a - b).mean()), 4),
                               "recordings_better": int(((a > b) if measure == "COnP_F1" else (a < b)).sum()),
                               "recordings_worse": int(((a < b) if measure == "COnP_F1" else (a > b)).sum()),
                               "p_value": statistics.paired_test(a, b)})
            for row, p_holm in zip(family, statistics.holm([r["p_value"] for r in family]), strict=True):
                row["p_value"] = round(row["p_value"], 5)
                row["p_holm"] = round(p_holm, 5)
                row["significant"] = p_holm < statistics.ALPHA
            rows += family
    return rows


def markdown_edits(table: list[dict], shares: list[dict]) -> str:
    lines = ["# Corrections a user needs per minute of audio", "",
             "Made by `tools/edits_summary.py` from the `edits` columns of `06_score.py`. One edit = one mouse action "
             "in a piano roll: wrong pitch, octave error, start off, merged (per sung note), missed, extra = 1 each; "
             "a sung note written as n pieces = n (delete n-1, stretch one); a note with a wrong pitch and a wrong start "
             "counts 2. \"With lengths\" adds one edit for each note with the right start and pitch whose end is off "
             "(COnPOff's tolerance). All edits of a test set / all its minutes; in brackets a 95% bootstrap interval "
             "over the recordings.", "", "## 1. Edits per minute of audio, without the note lengths", "",
             "| System | " + " | ".join(SHORT[t] for t in common.TEST_SETS) + " |",
             "|---|" + "---|" * len(common.TEST_SETS)]
    for column, title in (("edits_per_minute", None), ("edits_per_minute_with_lengths", "with the note lengths")):
        if title:
            lines += ["", f"## 2. Edits per minute of audio, {title}", "",
                      "| System | " + " | ".join(SHORT[t] for t in common.TEST_SETS) + " |",
                      "|---|" + "---|" * len(common.TEST_SETS)]
        low, high = ("ci_low", "ci_high") if column == "edits_per_minute" else ("with_lengths_ci_low", "with_lengths_ci_high")
        for run, name in SYSTEMS.items():
            cells = []
            for test_set in common.TEST_SETS:
                row = next((r for r in table if r["system"] == run and r["test_set"] == test_set), None)
                cells.append(f"{row[column]:.1f} ({row[low]:.1f}-{row[high]:.1f})" if row else "")
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "## 3. Edits per sung (reference) note", "",
              "| System | " + " | ".join(SHORT[t] for t in common.TEST_SETS) + " |",
              "|---|" + "---|" * len(common.TEST_SETS)]
    for run, name in SYSTEMS.items():
        cells = [f"{r['edits_per_reference_note']:.3f}" if (r := next((x for x in table if x["system"] == run
                                                                        and x["test_set"] == t), None)) else ""
                 for t in common.TEST_SETS]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    names = [key.removesuffix("_share") for key in shares[0] if key.endswith("_share")] if shares else []
    lines += ["", "## 4. Where the full fine-tune's edits go (share of its edits, lengths left out)", "",
              "| Test set | Edits | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
    for row in shares:
        lines.append(f"| {SHORT[row['test_set']]} | {row['edits']} | "
                     + " | ".join(f"{100 * row[n + '_share']:.0f}%" for n in names) + " |")
    return "\n".join(lines) + "\n"


def markdown_rules(rows: list[dict]) -> str:
    lines = ["# Post-processing rules against the full fine-tune, recording by recording", "",
             "Made by `tools/edits_summary.py`. Mean change over the recordings (rule minus no rule; for COnP higher "
             "is better, for edits per minute lower is better), how many recordings got better / worse, and a paired "
             "Wilcoxon test, Holm-corrected within each test set and measure (8 rules). * = significant at 0.05.", ""]
    for measure, title in (("COnP_F1", "COnP F1"), ("edits_per_minute", "Edits per minute of audio")):
        lines += [f"## {title}", "", "| Rule | " + " | ".join(SHORT[t] for t in common.TEST_SETS) + " |",
                  "|---|" + "---|" * len(common.TEST_SETS)]
        for name in RULES.values():
            cells = []
            for test_set in common.TEST_SETS:
                row = next((r for r in rows if r["rule"] == name and r["test_set"] == test_set
                            and r["measure"] == measure), None)
                if not row:
                    cells.append("")
                    continue
                digits = 4 if measure == "COnP_F1" else 2
                cells.append(f"{row['mean_change']:+.{digits}f} ({row['recordings_better']}/{row['recordings_worse']}, "
                             f"p {row['p_holm']:.3f}){'*' if row['significant'] else ''}")
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    table, shares, tests = edits_table(), where_edits_go(), rule_tests()
    final, post = common.OUTPUTS / "final", common.OUTPUTS / "postprocess"
    final.mkdir(parents=True, exist_ok=True)
    post.mkdir(parents=True, exist_ok=True)
    common.write_csv(final / "edits_per_minute.csv", table)
    common.write_csv(final / "edits_share_full.csv", shares)
    (final / "edits_per_minute.md").write_text(markdown_edits(table, shares), encoding="utf-8")
    common.write_csv(post / "rule_significance.csv", tests)
    (post / "rule_significance.md").write_text(markdown_rules(tests), encoding="utf-8")
    print(markdown_edits(table, shares))
    print(markdown_rules(tests))
    print("Saved outputs/final/edits_per_minute.csv, .md, edits_share_full.csv and "
          "outputs/postprocess/rule_significance.csv, .md")


if __name__ == "__main__":
    main()
