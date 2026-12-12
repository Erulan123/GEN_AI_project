"""piano-roll examples of each error type, and a count of the split and wrong-pitch notes that come from vibrato or slides

1. Examples: for each error type of 06 (start off, wrong pitch, merged, split, missed, fake note), it picks 4 notes of
   the full fine-tune at random (fixed seed), one from each of N20EMv2, CSD English, CSD Korean and TONAS, and draws
   3 s around each: the labelled notes, the model's notes, the sung pitch (pYIN, from the curves 12_postprocess.py
   saved) and the onset strength. Figures: outputs/error_analysis/examples/<error>.png.
2. Vibrato and slides: for every reference note longer than 0.25 s it reads the sung pitch over the note and marks
   - vibrato: the pitch goes up and down around the note 3.5-9 times per second, by more than 0.3 semitone each way;
   - slide: the first or last 80 ms of the note are 0.75 semitone or more from the note's middle (a scoop into the
     note or a fall off it).
   It counts how often split, wrong-pitch and correct notes have each, so the error notes can be compared with the
   notes the model gets right. Table: outputs/error_analysis/vibrato_slides.md (and .csv).

It needs the saved pYIN curves in data/processed/features/ (run 12_postprocess.py once per test set).
Example: python tools/error_examples.py
         python tools/error_examples.py --run baseline --no-figures
"""

import argparse
import importlib
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
common = importlib.import_module("00_common")
scoring = common.load_script("06")
post = common.load_script("12")

TEST_SETS = ("n20emv2_test", "csd_test2", "csd_test3", "tonas_test")
NAMES = {"n20emv2_test": "N20EMv2", "csd_test2": "CSD English", "csd_test3": "CSD Korean", "tonas_test": "TONAS"}
ERRORS = ("onset_off", "wrong_pitch", "merged", "split", "missed", "extra")
TITLES = {"onset_off": "Start more than 50 ms off", "wrong_pitch": "Wrong pitch", "merged": "Two notes merged into one",
          "split": "One note split in two", "missed": "Missed note", "extra": "Fake note"}
WINDOW = 1.5
PIECE = 32767 / 16000
MIN_LENGTH = 0.25
EDGE = 0.08
SLIDE = 0.75
VIBRATO_RATE = (3.5, 9.0)
VIBRATO_EXTENT = 0.3
SEED = 8
OUT = common.OUTPUTS / "error_analysis"
REF_COLOR, PRED_COLOR, F0_COLOR, MARK = "#9a9a9a", "#00b894", "#257de0", "#e0245e"


def load(run: str, test_set: str) -> list[dict]:
    """one entry per recording: notes, error labels, predicted notes per reference note, fake notes, curves"""
    dataset, _ = common.split_test_set(test_set)
    songs = []
    for row in common.read_split(test_set):
        midi = common.OUTPUTS / run / test_set / "midi" / f"{row['id']}.mid"
        cache = post.FEATURES / dataset / f"{row['id']}.npz"
        if not midi.exists() or not cache.exists():
            continue
        reference = common.read_notes(common.LABELS / dataset / f"{row['id']}.csv")
        prediction = scoring.read_prediction(midi)
        labels, got, _ = scoring.note_errors(reference, prediction)
        fake = [p for p in prediction if all(scoring.overlap(p, r) == 0 for r in reference)]
        saved = np.load(cache)
        songs.append({"id": row["id"], "test_set": test_set, "reference": reference, "prediction": prediction,
                      "labels": labels, "got": got, "fake": np.array(fake).reshape(-1, 3),
                      "times": saved["times"], "f0": saved["f0"], "onset": saved["onset_raw"]})
    return songs


def note_shape(times: np.ndarray, f0: np.ndarray, note: np.ndarray) -> dict | None:
    """vibrato rate and extent, and the pitch at the note's edges, from the sung pitch over one note"""
    inside = (times >= note[0]) & (times < note[1]) & np.isfinite(f0)
    if note[1] - note[0] < MIN_LENGTH or inside.sum() < 10:
        return None
    t, p = times[inside], f0[inside]
    middle = np.median(p[(t >= note[0] + EDGE) & (t < note[1] - EDGE)]) if np.any(
        (t >= note[0] + EDGE) & (t < note[1] - EDGE)) else np.median(p)
    start, end = p[t < note[0] + EDGE], p[t >= note[1] - EDGE]
    core = (t >= note[0] + EDGE) & (t < note[1] - EDGE)
    rate = extent = 0.0
    if core.sum() >= 10:
        tc, pc = t[core], p[core]
        wobble = pc - np.polyval(np.polyfit(tc, pc, 1), tc)
        crossings = np.count_nonzero(np.diff(np.sign(wobble)) != 0)
        rate = crossings / 2 / (tc[-1] - tc[0]) if tc[-1] > tc[0] else 0.0
        extent = (np.percentile(wobble, 90) - np.percentile(wobble, 10)) / 2
    slide_in = len(start) > 0 and abs(np.median(start) - middle) >= SLIDE
    slide_out = len(end) > 0 and abs(np.median(end) - middle) >= SLIDE
    return {"vibrato": VIBRATO_RATE[0] <= rate <= VIBRATO_RATE[1] and extent >= VIBRATO_EXTENT,
            "slide": bool(slide_in or slide_out), "slide_in": bool(slide_in), "slide_out": bool(slide_out),
            "sung": float(middle), "rate": rate, "extent": extent}


def vibrato_slides(songs: list[dict]) -> list[dict]:
    rows = []
    for kind in ("correct", "split", "wrong_pitch"):
        for test_set in TEST_SETS:
            shapes = [note_shape(s["times"], s["f0"], ref)
                      for s in songs if s["test_set"] == test_set
                      for ref, note in zip(s["reference"], s["labels"], strict=True) if kind in note]
            shapes = [x for x in shapes if x is not None]
            if not shapes:
                continue
            rows.append({"test_set": test_set, "kind": kind, "notes": len(shapes),
                         "vibrato": np.mean([x["vibrato"] for x in shapes]),
                         "slide": np.mean([x["slide"] for x in shapes]),
                         "slide_in": np.mean([x["slide_in"] for x in shapes]),
                         "either": np.mean([x["vibrato"] or x["slide"] for x in shapes])})
    return rows


def wrong_pitch_side(songs: list[dict]) -> list[dict]:
    """for wrong-pitch notes: does the sung pitch (pYIN) agree with the label, with the model, or with neither"""
    rows = []
    for test_set in TEST_SETS:
        counts = {"label": 0, "model": 0, "neither": 0, "unvoiced": 0}
        for s in (s for s in songs if s["test_set"] == test_set):
            for ref, note, preds in zip(s["reference"], s["labels"], s["got"], strict=True):
                if "wrong_pitch" not in note:
                    continue
                inside = (s["times"] >= ref[0]) & (s["times"] < ref[1]) & np.isfinite(s["f0"])
                if inside.sum() < 3:
                    counts["unvoiced"] += 1
                    continue
                sung = np.median(s["f0"][inside])
                near_label, near_model = abs(sung - ref[2]) < 0.5, abs(sung - preds[0][2]) < 0.5
                counts["label" if near_label else "model" if near_model else "neither"] += 1
        total = sum(counts.values())
        if total:
            rows.append({"test_set": test_set, "notes": total, **{k: v / total for k, v in counts.items()}})
    return rows


def pick(songs: list[dict], error: str, rng: np.random.Generator) -> list[tuple[dict, np.ndarray]]:
    """one random example per test set: the song and the note (reference note, or predicted note for fake notes)"""
    chosen = []
    for test_set in TEST_SETS:
        pool = [(s, s["fake"][i]) for s in songs if s["test_set"] == test_set for i in range(len(s["fake"]))] \
            if error == "extra" else \
            [(s, s["reference"][i]) for s in songs if s["test_set"] == test_set
             for i, note in enumerate(s["labels"]) if error in note]
        if pool:
            chosen.append(pool[rng.integers(len(pool))])
    return chosen


def draw(error: str, examples: list[tuple[dict, np.ndarray]], path: Path, run: str) -> None:
    fig, axes = plt.subplots(2, len(examples), figsize=(4.2 * len(examples), 4.6), squeeze=False,
                             gridspec_kw={"height_ratios": [4, 1]}, sharex="col")
    for col, (song, note) in enumerate(examples):
        centre = (note[0] + min(note[1], note[0] + 1.0)) / 2
        lo, hi = centre - WINDOW, centre + WINDOW
        ax, ax_on = axes[0, col], axes[1, col]
        shown = [n for n in (*song["reference"], *song["prediction"]) if n[1] > lo and n[0] < hi]
        pitches = [n[2] for n in shown] + [note[2]]
        sung = (song["times"] >= lo) & (song["times"] <= hi)
        f0 = song["f0"][sung]
        near = f0[np.isfinite(f0) & (np.abs(f0 - np.median(pitches)) <= 8)]  # pYIN's stray jumps don't set the scale
        if len(near):
            pitches += [near.min(), near.max()]
        for ref in song["reference"]:
            if ref[1] > lo and ref[0] < hi:
                ax.add_patch(Rectangle((ref[0], ref[2] - 0.5), ref[1] - ref[0], 1.0, color=REF_COLOR, alpha=0.45, lw=0))
        for pred in song["prediction"]:
            if pred[1] > lo and pred[0] < hi:
                ax.add_patch(Rectangle((pred[0], pred[2] - 0.22), pred[1] - pred[0], 0.44, color=PRED_COLOR, lw=0))
        ax.plot(song["times"][sung], f0, color=F0_COLOR, lw=1.2)
        ax.add_patch(Rectangle((note[0], note[2] - 0.6), note[1] - note[0], 1.2, fill=False, ec=MARK, lw=1.6))
        for border in np.arange(np.ceil(lo / PIECE), np.floor(hi / PIECE) + 1) * PIECE:
            ax.axvline(border, color="#bbbbbb", ls=":", lw=1)
            ax_on.axvline(border, color="#bbbbbb", ls=":", lw=1)
        ax.set_xlim(lo, hi)
        ax.set_ylim(min(pitches) - 2, max(pitches) + 2)
        ax.set_title(f"{NAMES[song['test_set']]} {song['id']} @ {note[0]:.2f} s", fontsize=9)
        ax.set_ylabel("MIDI pitch" if col == 0 else "")
        ax_on.plot(song["times"][sung], song["onset"][sung], color="#666666", lw=0.8)
        ax_on.set_xlabel("time (s)")
        ax_on.set_yticks([])
        ax_on.set_ylabel("onset" if col == 0 else "")
        for a in (ax, ax_on):
            for side in ("top", "right"):
                a.spines[side].set_visible(False)
    fig.suptitle(f"{TITLES[error]} ({run}): grey = labels, green = model, blue = sung pitch (pYIN), "
                 f"red box = the note, dotted = 2.048 s piece border", fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default="full")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)

    songs = [s for ts in TEST_SETS for s in load(args.run, ts)]
    if not args.no_figures:
        rng = np.random.default_rng(SEED)
        for error in ERRORS:
            path = OUT / "examples" / f"{args.run}_{error}.png"
            draw(error, pick(songs, error, rng), path, args.run)
            print(f"wrote {common.relative(path)}")

    rows = vibrato_slides(songs)
    sides = wrong_pitch_side(songs)
    common.write_csv(OUT / f"vibrato_slides_{args.run}.csv", rows)
    lines = [f"# Vibrato and slides in split and wrong-pitch notes ({args.run})", "",
             "Made by `tools/error_examples.py`. Reference notes longer than 0.25 s with a pYIN pitch. Vibrato: the",
             f"sung pitch goes up and down {VIBRATO_RATE[0]}-{VIBRATO_RATE[1]} times per second by at least "
             f"{VIBRATO_EXTENT} semitone each way.",
             f"Slide: the first or last {1000 * EDGE:.0f} ms are {SLIDE} semitone or more from the note's middle "
             "(scoop in, or fall off).",
             "Compare each error row with the correct row of the same test set: a rate well above it means the error",
             "comes with vibrato or slides more than other notes do.", "",
             "| Test set | Notes | Count | Vibrato | Slide (in or out) | Slide in | Either |", "|---|---|---|---|---|---|---|"]
    for test_set in TEST_SETS:
        for row in rows:
            if row["test_set"] == test_set:
                lines.append(f"| {NAMES[test_set]} | {row['kind']} | {row['notes']} | {row['vibrato']:.1%} "
                             f"| {row['slide']:.1%} | {row['slide_in']:.1%} | {row['either']:.1%} |")
    lines += ["", "## Wrong-pitch notes: who does the singer agree with?", "",
              "The sung pitch is the pYIN median over the labelled note; it agrees with a pitch when it is within",
              "half a semitone.", "",
              "| Test set | Wrong-pitch notes | Sung = label (model wrong) | Sung = model (singer off the label) "
              "| Neither | No pYIN pitch |", "|---|---|---|---|---|---|"]
    for row in sides:
        lines.append(f"| {NAMES[row['test_set']]} | {row['notes']} | {row['label']:.1%} | {row['model']:.1%} "
                     f"| {row['neither']:.1%} | {row['unvoiced']:.1%} |")
    path = OUT / f"vibrato_slides_{args.run}.md"
    path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
