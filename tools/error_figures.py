"""draws the figures for the piece-border check and the corrections score

26_missed_at_piece_borders.png: how often a note that crosses a 2.048 s piece border is missed, by how long before
    the border it starts, against notes inside one piece (from tools/piece_borders.py).
27_edits_per_minute.png: corrections a user needs per minute of audio, baseline / decoder only / full fine-tune,
    with 95% intervals (from tools/edits_summary.py).
The numbers behind both are in outputs/error_analysis/piece_borders.md and outputs/final/edits_per_minute.md.
Example: python tools/error_figures.py
"""

import importlib
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
common = importlib.import_module("00_common")

FIGURES = common.OUTPUTS / "final" / "figures"
MODELS = {"baseline": "baseline", "decoder": "decoder only", "full": "full fine-tune"}
COLORS = {"baseline": "#257de0", "decoder": "#f47230", "full": "#00b894"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
SHORT = {"n20emv2_test": "N20EMv2", "csd_test2": "CSD English", "csd_test3": "CSD Korean",
         "tonas_test": "TONAS", "opencpop_test": "Opencpop", "ismir2014_test": "ISMIR2014"}


def style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=TEXT, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def missed_at_borders() -> None:
    rows = common.read_csv(common.OUTPUTS / "error_analysis" / "piece_borders.csv")
    bins = list(dict.fromkeys(r["bin"] for r in rows if r["check"].startswith("missed, crossing")))
    fig, ax = plt.subplots(figsize=(7.0, 3.4), dpi=200)
    width, gap = 0.26, 0.02
    x = np.arange(len(bins))
    inside = {}
    for k, (run, name) in enumerate(MODELS.items()):
        group = [r for r in rows if r["run"] == run and r["check"].startswith("missed, crossing")]
        rates = []
        for label in bins:
            n = sum(int(r["notes_in"]) for r in group if r["bin"] == label)
            m = sum(int(r["errors_in"]) for r in group if r["bin"] == label)
            rates.append(100 * m / n if n else np.nan)
        crossing = [r for r in rows if r["run"] == run and r["check"] == "note crosses a border" and r["error"] == "missed"]
        inside[run] = 100 * sum(int(r["errors_out"]) for r in crossing) / sum(int(r["notes_out"]) for r in crossing)
        positions = x + (k - 1) * (width + gap)
        ax.bar(positions, rates, width, color=COLORS[run], label=name, edgecolor="white", linewidth=1)
        if run == "full":
            for pos, rate in zip(positions[:2], rates[:2], strict=True):
                ax.text(pos, rate + 0.6, f"{rate:.0f}%", ha="center", va="bottom", fontsize=8, color=TEXT)
    level = np.mean(list(inside.values()))
    ax.axhline(level, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(3.0, level + 0.6, f"notes inside one piece: {level:.1f}%", ha="center", va="bottom",
            fontsize=8, color=MUTED)
    ax.set_xticks(x, [b.replace("-", "–") for b in bins], fontsize=8)
    ax.set_xlabel("the note starts this long before a piece border", fontsize=9, color=TEXT)
    ax.set_ylabel("missed notes (%)", fontsize=9, color=TEXT)
    ax.set_title("Notes that start just before a 2.048 s piece border are often missed\n(all 6 test sets together)",
                 fontsize=10, color=TEXT, loc="left")
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1.0, 0.92))
    fig.tight_layout()
    fig.savefig(FIGURES / "26_missed_at_piece_borders.png")
    plt.close(fig)


def edits_per_minute() -> None:
    rows = common.read_csv(common.OUTPUTS / "final" / "edits_per_minute.csv")
    fig, ax = plt.subplots(figsize=(7.0, 3.4), dpi=200)
    sets = list(common.TEST_SETS)
    x = np.arange(len(sets))
    width, gap = 0.26, 0.02
    for k, (run, name) in enumerate(MODELS.items()):
        found = {r["test_set"]: r for r in rows if r["system"] == run}
        values = np.array([float(found[t]["edits_per_minute"]) for t in sets])
        low = values - np.array([float(found[t]["ci_low"]) for t in sets])
        high = np.array([float(found[t]["ci_high"]) for t in sets]) - values
        positions = x + (k - 1) * (width + gap)
        ax.bar(positions, values, width, color=COLORS[run], label=name, edgecolor="white", linewidth=1,
               yerr=[low, high], error_kw={"ecolor": MUTED, "elinewidth": 0.8, "capsize": 0})
        if run == "full":
            for pos, value, up in zip(positions, values, high, strict=True):
                ax.text(pos, value + up + 2, f"{value:.0f}", ha="center", va="bottom", fontsize=7, color=TEXT)
    ax.set_xticks(x, [SHORT[t] for t in sets], fontsize=8)
    ax.set_ylabel("edits per minute of audio", fontsize=9, color=TEXT)
    ax.set_title("Corrections a user needs per minute of singing (lower is better, 95% intervals)",
                 fontsize=10, color=TEXT, loc="left")
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES / "27_edits_per_minute.png")
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    missed_at_borders()
    edits_per_minute()
    print(f"Saved {common.relative(FIGURES / '26_missed_at_piece_borders.png')} and 27_edits_per_minute.png")


if __name__ == "__main__":
    main()
