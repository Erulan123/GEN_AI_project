"""looks at why CSD Korean gets worse after fine-tuning: which note starts move, by how much, and in which direction

Fine-tuning on English singing makes CSD Korean slightly worse (COnP -0.02 to -0.03) except for decoder-only, and
the extra errors are note starts more than 50 ms off (12.6% -> 15.8% of the reference notes with the full fine-tune).
The singer is the same as in the English training songs, so this compares the same voice in two languages.

For every run and test set it takes each reference note that got exactly one predicted note with the right pitch
(06's "correct" or "onset_off" notes) and measures the signed start error, predicted minus labelled (> 0: late).
It also splits the start errors by the note's context in the labels: a note sung straight after the previous one
(legato, gap < 20 ms, where the new syllable's consonant sits between the two vowels) and a note after a rest.

Then it follows each Korean reference note from the baseline to each fine-tune: which notes had a good start before
and an off start after, and whether those are legato notes. Last, it moves every predicted note of a run 10 ms later
and scores again, to see how much of the loss one global shift explains (a diagnosis only: an offset chosen on a test
set can't be used as a fix).

Tables: outputs/error_analysis/korean_forgetting.md (and .csv).
Example: python tools/korean_forgetting.py
"""

import argparse
import importlib
import sys
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
common = importlib.import_module("00_common")
scoring = common.load_script("06")

RUNS = ("baseline", "lora4", "lora16", "decoder", "full")
TRAINED = {"baseline": "0", "lora4": "0.29 M", "lora16": "1.2 M", "decoder": "26 M (encoder frozen)", "full": "47 M"}
TEST_SETS = ("csd_test2", "csd_test3", "n20emv2_test")
NAMES = {"csd_test2": "CSD English", "csd_test3": "CSD Korean", "n20emv2_test": "N20EMv2", "csd_train": "CSD English (train)"}
LEGATO_GAP = 0.02
PERCENTILES = (5, 25, 50, 75, 95)
SHIFT_TEST = 0.010
OUT = common.OUTPUTS / "error_analysis"


def collect(run: str, test_set: str) -> dict | None:
    """per reference note: recording id, error labels, signed start error (nan unless one prediction), legato flag"""
    dataset, _ = common.split_test_set(test_set)
    midi_dir = common.OUTPUTS / run / test_set / "midi"
    if not midi_dir.exists():
        return None
    ids, labels, shift, legato, length = [], [], [], [], []
    for row in common.read_split(test_set):
        path = midi_dir / f"{row['id']}.mid"
        if not path.exists():
            continue
        reference = common.read_notes(common.LABELS / dataset / f"{row['id']}.csv")
        prediction = scoring.read_prediction(path)
        note_labels, got, _ = scoring.note_errors(reference, prediction)
        gap = np.full(len(reference), np.inf)
        gap[1:] = reference[1:, 0] - reference[:-1, 1]
        for i, (note, preds) in enumerate(zip(note_labels, got, strict=True)):
            single = len(preds) == 1 and not set(note) & {"merged", "split", "missed", "wrong_pitch", "octave_error"}
            shift.append(preds[0][0] - reference[i, 0] if single else np.nan)
        ids += [row["id"]] * len(reference)
        labels += note_labels
        legato.append(gap < LEGATO_GAP)
        length.append(reference[:, 1] - reference[:, 0])
    return {"id": np.array(ids), "labels": labels, "shift": np.array(shift),
            "legato": np.concatenate(legato), "length": np.concatenate(length),
            "onset_off": np.array(["onset_off" in note for note in labels])}


def label_statistics(test_set: str) -> dict:
    dataset, _ = common.split_test_set(test_set)
    lengths, gaps, rates = [], [], []
    for row in common.read_split(test_set):
        notes = common.read_notes(common.LABELS / dataset / f"{row['id']}.csv")
        lengths.append(notes[:, 1] - notes[:, 0])
        gaps.append(notes[1:, 0] - notes[:-1, 1])
        rates.append(len(notes) / (notes[-1, 1] - notes[0, 0]))
    lengths, gaps = np.concatenate(lengths), np.concatenate(gaps)
    return {"notes": len(lengths), "median_length": np.median(lengths), "short": np.mean(lengths < 0.25),
            "legato": np.mean(gaps < LEGATO_GAP), "rate": np.mean(rates)}


def shift_row(run: str, test_set: str, data: dict) -> dict:
    s = data["shift"][~np.isnan(data["shift"])]
    leg = data["legato"]
    off = data["onset_off"]
    return {"run": run, "test_set": test_set, "matched": len(s),
            "mean_ms": 1000 * np.mean(s), "median_ms": 1000 * np.median(s),
            "mad_ms": 1000 * np.median(np.abs(s - np.median(s))),
            **{f"p{q}_ms": 1000 * v for q, v in zip(PERCENTILES, np.percentile(s, PERCENTILES), strict=True)},
            "late_share": np.mean(s > scoring.ONSET_TOLERANCE), "early_share": np.mean(s < -scoring.ONSET_TOLERANCE),
            "onset_off_all": np.mean(off),
            "onset_off_legato": np.mean(off[leg]), "onset_off_after_rest": np.mean(off[~leg])}


def transitions(base: dict, other: dict) -> dict:
    """notes whose start was fine with the baseline and is off with the other run, and the other way round"""
    assert np.array_equal(base["id"], other["id"])
    good = np.array([note == ["correct"] for note in base["labels"]])
    became_off = good & other["onset_off"]
    fixed = base["onset_off"] & np.array([note == ["correct"] for note in other["labels"]])
    return {"became_off": int(became_off.sum()), "fixed": int(fixed.sum()),
            "became_off_legato": float(np.mean(base["legato"][became_off])) if became_off.any() else np.nan,
            "legato_overall": float(np.mean(base["legato"])),
            "became_off_late": float(np.mean(other["shift"][became_off] > 0)) if became_off.any() else np.nan,
            "became_off_median_ms": float(1000 * np.nanmedian(other["shift"][became_off])) if became_off.any() else np.nan}


def shifted_scores(run: str, test_set: str, shift: float) -> tuple[float, float]:
    """share of reference notes with the start off, and mean COnP F1, after moving every predicted note by shift"""
    dataset, _ = common.split_test_set(test_set)
    off = total = 0
    conp = []
    for row in common.read_split(test_set):
        reference = common.read_notes(common.LABELS / dataset / f"{row['id']}.csv")
        prediction = scoring.read_prediction(common.OUTPUTS / run / test_set / "midi" / f"{row['id']}.mid").copy()
        prediction[:, :2] += shift
        off += scoring.count_errors(reference, prediction)["onset_off"]
        total += len(reference)
        conp.append(scoring.score(reference, prediction)["COnP"][2])
    return off / total, float(np.mean(conp))


def per_song_shift(data: dict) -> dict[str, float]:
    return {song: float(np.nanmedian(data["shift"][data["id"] == song])) for song in np.unique(data["id"])}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="+", default=list(RUNS))
    args = parser.parse_args(argv)

    data = {(run, ts): collect(run, ts) for run in args.runs for ts in TEST_SETS}
    data = {key: value for key, value in data.items() if value is not None}
    rows = [shift_row(run, ts, d) for (run, ts), d in data.items()]
    common.write_csv(OUT / "korean_forgetting.csv", rows)

    lines = ["# Why CSD Korean gets worse after fine-tuning", "",
             "Made by `tools/korean_forgetting.py`. Start error = predicted start minus labelled start, over the",
             "reference notes that got exactly one predicted note with the right pitch (06's `correct` and `onset_off`",
             f"notes). Late / early: more than {1000 * scoring.ONSET_TOLERANCE:.0f} ms. Legato: the note starts less than",
             f"{1000 * LEGATO_GAP:.0f} ms after the previous labelled note ends (no rest in between).", "",
             "## 1. The labels: same singer, different songs", "",
             "| Songs | Notes | Median length | Notes < 0.25 s | Legato | Notes per second |", "|---|---|---|---|---|---|"]
    for ts in ("csd_train", "csd_test2", "csd_test3"):
        try:
            st = label_statistics(ts)
        except FileNotFoundError:
            continue
        name = "CSD train (English 1-40)" if ts == "csd_train" else NAMES[ts]
        lines.append(f"| {name} | {st['notes']} | {st['median_length']:.3f} s | {st['short']:.1%} | {st['legato']:.1%} "
                     f"| {st['rate']:.2f} |")

    lines += ["", "## 2. Start errors per model", "",
              "| Test set | Model | Trained weights | Notes | Mean | Median | Spread (MAD) | Late | Early "
              "| Start off: all | legato | after a rest |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for ts in TEST_SETS:
        for row in rows:
            if row["test_set"] != ts:
                continue
            lines.append(f"| {NAMES[ts]} | {row['run']} | {TRAINED.get(row['run'], '?')} | {row['matched']} "
                         f"| {row['mean_ms']:+.1f} ms | {row['median_ms']:+.1f} ms | {row['mad_ms']:.1f} ms "
                         f"| {row['late_share']:.1%} | {row['early_share']:.1%} | {row['onset_off_all']:.1%} "
                         f"| {row['onset_off_legato']:.1%} | {row['onset_off_after_rest']:.1%} |")

    lines += ["", "## 3. Korean notes whose start goes from right to off (baseline -> fine-tune)", "",
              "Became off: notes that were fully correct with the baseline and have a start more than 50 ms off after",
              "fine-tuning. Fixed: the other way round. Legato share: of the notes that became off (all Korean notes:",
              "see the last column). Late: of the notes that became off, the share whose new start is late.", "",
              "| Model | Became off | Fixed | Net | Legato share (all notes) | Late | Median start error |",
              "|---|---|---|---|---|---|---|"]
    base = data.get(("baseline", "csd_test3"))
    stats_lines = []
    for run in args.runs:
        other = data.get((run, "csd_test3"))
        if run == "baseline" or base is None or other is None:
            continue
        t = transitions(base, other)
        legato_off = int(round(t["became_off_legato"] * t["became_off"]))
        table = [[legato_off, t["became_off"] - legato_off],
                 [int(base["legato"].sum()) - legato_off, int((~base["legato"]).sum()) - (t["became_off"] - legato_off)]]
        _, p = fisher_exact(table)
        lines.append(f"| {run} | {t['became_off']} | {t['fixed']} | {t['became_off'] - t['fixed']:+d} "
                     f"| {t['became_off_legato']:.1%} ({t['legato_overall']:.1%}, p = {p:.2g}) "
                     f"| {t['became_off_late']:.1%} | {t['became_off_median_ms']:+.0f} ms |")
        b, o = per_song_shift(base), per_song_shift(other)
        songs = sorted(set(b) & set(o))
        diff = np.array([o[s] - b[s] for s in songs])
        diff = diff[~np.isnan(diff)]
        p_song = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
        stats_lines.append(f"| {run} | {len(diff)} | {1000 * np.median(diff):+.1f} ms | {np.mean(diff > 0):.0%} "
                           f"| {p_song:.2g} |")

    lines += ["", "## 4. Does the whole song move? (per-recording median start error, fine-tune minus baseline)", "",
              "A positive change means the fine-tune puts the Korean starts later than the baseline does.",
              "p: paired Wilcoxon over the 98 Korean recordings, not corrected.", "",
              "| Model | Recordings | Median change | Recordings later | p |", "|---|---|---|---|---|", *stats_lines]

    lines += ["", "## 5. Start error percentiles", "",
              "| Test set | Model | " + " | ".join(f"{q}%" for q in PERCENTILES) + " |",
              "|---|---|" + "---|" * len(PERCENTILES)]
    for row in rows:
        if row["test_set"] in ("csd_test2", "csd_test3"):
            lines.append(f"| {NAMES[row['test_set']]} | {row['run']} | "
                         + " | ".join(f"{row[f'p{q}_ms']:+.0f} ms" for q in PERCENTILES) + " |")

    lines += ["", f"## 6. Moving every predicted note {1000 * SHIFT_TEST:+.0f} ms (diagnosis only)", "",
              "If the fine-tune only moved all starts earlier, moving them back would undo the loss on Korean.", "",
              "| Test set | Model | Start off | Start off, moved | COnP | COnP, moved |", "|---|---|---|---|---|---|"]
    for ts in ("csd_test3", "csd_test2"):
        for run in ("baseline", "decoder", "full"):
            if (run, ts) not in data:
                continue
            off0, conp0 = shifted_scores(run, ts, 0.0)
            off1, conp1 = shifted_scores(run, ts, SHIFT_TEST)
            lines.append(f"| {NAMES[ts]} | {run} | {off0:.1%} | {off1:.1%} | {conp0:.4f} | {conp1:.4f} |")
    lines.append("")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "korean_forgetting.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
