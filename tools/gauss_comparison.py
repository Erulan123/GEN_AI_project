"""compares the Gaussian time loss (decoder_gauss) with the plain decoder-only fine-tune (decoder) on every test set

The two models differ only by the training loss: same start checkpoint, same frozen encoder, same data, steps, lr and
checkpoint choice on N20EMv2 valid. So any difference comes from the loss. For each test set it gives:

- COn, COnP and COnPOff F1 (mean over recordings, as 11_statistics.py) and the paired Wilcoxon test per recording,
  Holm-corrected over the test sets of each metric;
- the error types of 06 as a share of the reference notes, and the per-recording share of note starts more than
  50 ms off, also tested (this is the error the loss aims at);
- how precise the note starts are: for each reference note that got exactly one predicted note with the right pitch
  (06's "correct" and "onset_off" notes, as tools/korean_forgetting.py), the signed start error. The loss should
  pull starts that are a few steps off closer, so it should show up in the median |error| and the share within 20 ms.

Tables: outputs/fine_tuning/gaussian_loss_results.md (and .csv).
Example: python tools/gauss_comparison.py
"""

import importlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
common = importlib.import_module("00_common")
statistics = common.load_script("11")
forgetting = importlib.import_module("korean_forgetting")

RUNS = ("decoder", "decoder_gauss")
NAMES = {"n20emv2_test": "N20EMv2", "csd_test2": "CSD English", "csd_test3": "CSD Korean", "tonas_test": "TONAS",
         "opencpop_test": "Opencpop", "ismir2014_test": "ISMIR2014"}
METRICS = ["COn_F1", "COnP_F1", "COnPOff_F1", "onset_off_share"]
ERRORS = ["correct", "onset_off", "wrong_pitch", "merged", "split", "missed", "extra"]
OUT = common.OUTPUTS / "fine_tuning"


def per_recording(run: str, test_set: str) -> dict[str, dict[str, float]] | None:
    path = common.OUTPUTS / run / test_set / "scores.csv"
    if not path.exists():
        return None
    rows = {}
    for row in common.recording_rows(path):
        values = {metric: float(row[metric]) for metric in METRICS[:3]}
        values["onset_off_share"] = int(row["onset_off"]) / max(int(row["reference_notes"]), 1)
        rows[row["song"]] = values
    return rows


def error_shares(run: str, test_set: str) -> dict[str, float]:
    total = common.average_row(common.OUTPUTS / run / test_set / "scores.csv")
    reference = float(total["reference_notes"])
    return {error: 100 * float(total[error]) / reference for error in ERRORS}


def start_errors(run: str, test_set: str) -> dict[str, float]:
    shift = forgetting.collect(run, test_set)["shift"]
    shift = 1000 * shift[~np.isnan(shift)]
    return {"matched": len(shift), "median_ms": float(np.median(shift)),
            "median_abs_ms": float(np.median(np.abs(shift))),
            "within_20ms": 100 * float(np.mean(np.abs(shift) <= 20)),
            "within_50ms": 100 * float(np.mean(np.abs(shift) <= 50))}


def main() -> None:
    test_sets = [t for t in common.TEST_SETS if all(per_recording(run, t) for run in RUNS)]
    if not test_sets:
        sys.exit("No test set is scored for both decoder and decoder_gauss: run 05 and 06 first (see the README).")

    rows = []
    for metric in METRICS:
        family = []
        for test_set in test_sets:
            a, b = (per_recording(run, test_set) for run in RUNS)
            songs = sorted(a)
            if songs != sorted(b):
                sys.exit(f"{test_set}: decoder and decoder_gauss were scored on different recordings")
            x = np.array([a[song][metric] for song in songs])
            y = np.array([b[song][metric] for song in songs])
            family.append({"test_set": test_set, "metric": metric, "n": len(songs),
                           "decoder": round(float(x.mean()), 4), "decoder_gauss": round(float(y.mean()), 4),
                           "difference": round(float((y - x).mean()), 4), "p_value": statistics.paired_test(y, x)})
        for row, p_holm in zip(family, statistics.holm([row["p_value"] for row in family]), strict=True):
            row["p_value"] = round(row["p_value"], 5)
            row["p_holm"] = round(p_holm, 5)
            row["significant"] = p_holm < statistics.ALPHA
        rows += family

    errors = {(run, t): error_shares(run, t) for run in RUNS for t in test_sets}
    starts = {(run, t): start_errors(run, t) for run in RUNS for t in test_sets}

    OUT.mkdir(parents=True, exist_ok=True)
    common.write_csv(OUT / "gaussian_loss_results.csv", rows)
    lines = [
        "# Gaussian time loss against decoder-only",
        "",
        "Made by `tools/gauss_comparison.py`. Both models are decoder-only fine-tunes (encoder frozen) from the same",
        "official checkpoint, trained with the same data, steps, lr and checkpoint choice; `decoder_gauss` uses the",
        "Gaussian time loss (σ = 2 steps = 20 ms on the 206 shift tokens) instead of the one-hot cross-entropy.",
        "Mean over recordings; p is the paired Wilcoxon test per recording, Holm-corrected over the test sets of each",
        "metric (as in `11_statistics.py`). **Bold**: significant after Holm (p_holm < 0.05).",
        "",
    ]
    titles = {"COn_F1": "COn F1 (start within 50 ms, pitch not checked)", "COnP_F1": "COnP F1 (start and pitch)",
              "COnPOff_F1": "COnPOff F1 (start, pitch and end)",
              "onset_off_share": "Share of reference notes whose start is more than 50 ms off, per recording (lower is better)"}
    for metric in METRICS:
        lines += [f"## {titles[metric]}", "", "| Test set | n | Decoder only | Gaussian loss | Difference | p | p (Holm) |",
                  "|---|---|---|---|---|---|---|"]
        scale = 100 if metric == "onset_off_share" else 1
        unit = "%" if metric == "onset_off_share" else ""
        for row in (r for r in rows if r["metric"] == metric):
            difference = f"{scale * row['difference']:+.3f}{unit}"
            if row["significant"]:
                difference = f"**{difference}**"
            lines.append(f"| {NAMES[row['test_set']]} | {row['n']} | {scale * row['decoder']:.3f}{unit} | "
                         f"{scale * row['decoder_gauss']:.3f}{unit} | {difference} | {row['p_value']:.4f} | "
                         f"{row['p_holm']:.4f} |")
        lines.append("")

    lines += ["## Error types (share of all reference notes, decoder only → Gaussian loss)", "",
              "| Test set | " + " | ".join(ERRORS) + " |", "|---" * (len(ERRORS) + 1) + "|"]
    for t in test_sets:
        cells = [f"{errors[('decoder', t)][e]:.1f} → {errors[('decoder_gauss', t)][e]:.1f}%" for e in ERRORS]
        lines.append(f"| {NAMES[t]} | " + " | ".join(cells) + " |")
    lines += ["", "## How precise the note starts are (decoder only → Gaussian loss)", "",
              "Reference notes with exactly one predicted note of the right pitch; signed error = predicted − labelled "
              "start (> 0: late).", "",
              "| Test set | matched notes | median error | median abs. error | within 20 ms | within 50 ms |",
              "|---|---|---|---|---|---|"]
    for t in test_sets:
        a, b = starts[("decoder", t)], starts[("decoder_gauss", t)]
        lines.append(f"| {NAMES[t]} | {a['matched']} → {b['matched']} | {a['median_ms']:+.0f} → {b['median_ms']:+.0f} ms | "
                     f"{a['median_abs_ms']:.0f} → {b['median_abs_ms']:.0f} ms | {a['within_20ms']:.1f} → "
                     f"{b['within_20ms']:.1f}% | {a['within_50ms']:.1f} → {b['within_50ms']:.1f}% |")
    lines.append("")
    (OUT / "gaussian_loss_results.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {common.relative(OUT / 'gaussian_loss_results.md')} and .csv ({len(test_sets)} test sets)")
    for row in rows:
        if row["metric"] == "COnP_F1":
            print(f"  {row['test_set']:15s} COnP {row['decoder']:.3f} -> {row['decoder_gauss']:.3f} "
                  f"({row['difference']:+.3f}, p {row['p_value']:.4f}, p_holm {row['p_holm']:.4f})")


if __name__ == "__main__":
    main()
