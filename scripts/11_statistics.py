"""confidence intervals and significance tests, to see if the differences between systems are real"""

import importlib
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
common = importlib.import_module("00_common")

SYSTEMS = {
    "basic_pitch": "basic_pitch",
    "smstools": "published/smstools",
    "melotranscript": "published/melotranscript",
    "ryynanen": "published/ryynanen",
    "baseline": "baseline",
    "lora4": "lora4",
    "lora16": "lora16",
    "decoder": "decoder",
    "decoder_gauss": "decoder_gauss",  # its tests against decoder: tools/gauss_comparison.py
    "full": "full",
    "full_singing": "decoding/full_singing",
    "full_constrain": "decoding/full_constrain",
}
METRICS = ["COn_F1", "COnP_F1", "COnPOff_F1"]

COMPARISONS = [
    ("lora4", "baseline"), ("lora16", "baseline"), ("decoder", "baseline"), ("full", "baseline"),
    ("decoder", "lora4"), ("full", "decoder"),
    ("full_singing", "full"), ("full_constrain", "full_singing"),
    ("baseline", "basic_pitch"), ("full", "basic_pitch"),
    ("baseline", "smstools"), ("baseline", "melotranscript"), ("baseline", "ryynanen"),
    ("full", "smstools"), ("full", "melotranscript"), ("full", "ryynanen"),
]
RESAMPLES = 10_000
SEED = 0
ALPHA = 0.05


def bootstrap_ci(values: np.ndarray, resamples: int = RESAMPLES, seed: int = SEED) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(resamples, len(values)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def holm(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    m = len(p_values)
    adjusted, running_max = [0.0] * m, 0.0
    for rank, index in enumerate(order):
        running_max = max(running_max, (m - rank) * p_values[index])
        adjusted[index] = min(1.0, running_max)
    return adjusted


def paired_test(a: np.ndarray, b: np.ndarray) -> float:
    if np.allclose(a, b):
        return 1.0
    return float(stats.wilcoxon(a, b).pvalue)


def per_recording(run: str, test_set: str) -> dict[str, dict[str, float]] | None:
    path = common.OUTPUTS / run / test_set / "scores.csv"
    if not path.exists():
        return None
    return {row["song"]: {metric: float(row[metric]) for metric in METRICS} for row in common.recording_rows(path)}


def main() -> None:
    summary, comparisons = [], []
    for test_set in common.TEST_SETS:
        scores = {name: s for name, run in SYSTEMS.items() if (s := per_recording(run, test_set))}
        for name, recordings in scores.items():
            for metric in METRICS:
                values = np.array([recordings[song][metric] for song in recordings])
                low, high = bootstrap_ci(values)
                summary.append({"test_set": test_set, "system": name, "metric": metric, "n": len(values),
                                "mean": round(values.mean(), 4), "ci_low": round(low, 4), "ci_high": round(high, 4)})

        for metric in METRICS:
            family = []
            for a, b in COMPARISONS:
                if a not in scores or b not in scores:
                    continue
                songs = sorted(scores[a])
                if songs != sorted(scores[b]):
                    sys.exit(f"{test_set}: {a} and {b} were scored on different recordings")
                x = np.array([scores[a][song][metric] for song in songs])
                y = np.array([scores[b][song][metric] for song in songs])
                family.append({"test_set": test_set, "metric": metric, "system_a": a, "system_b": b, "n": len(songs),
                               "mean_difference": round(float((x - y).mean()), 4), "p_value": paired_test(x, y)})
            for row, p_holm in zip(family, holm([row["p_value"] for row in family]), strict=True):
                row["p_value"] = round(row["p_value"], 5)
                row["p_holm"] = round(p_holm, 5)
                row["significant"] = p_holm < ALPHA
            comparisons += family

    out_dir = common.OUTPUTS / "final"
    out_dir.mkdir(parents=True, exist_ok=True)
    common.write_csv(out_dir / "statistics.csv", summary)
    common.write_csv(out_dir / "comparisons.csv", comparisons)
    print(f"{len(summary)} averages with confidence intervals, {len(comparisons)} paired comparisons")
    print(f"Saved {common.relative(out_dir / 'statistics.csv')} and comparisons.csv")

    for row in comparisons:
        if row["metric"] == "COnP_F1" and row["significant"]:
            print(f"  {row['test_set']:15s} {row['system_a']:>14s} vs {row['system_b']:14s} "
                  f"{row['mean_difference']:+.3f}  (p_holm {row['p_holm']:.4f}, n={row['n']})")


if __name__ == "__main__":
    main()
