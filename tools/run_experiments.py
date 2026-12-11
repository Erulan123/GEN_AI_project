"""runs a list of experiments one after another (transcribe, then score)"""

import argparse
import importlib
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
common = importlib.import_module("00_common")

PROGRESS = common.OUTPUTS / "experiments_progress.txt"
OOM_TEXT = ("CUDA out of memory", "OutOfMemoryError")

MODELS = {
    "baseline": [],
    "lora4": ["--checkpoint", "g8_lora4@best.ckpt"],
    "lora16": ["--checkpoint", "g8_lora16@best.ckpt"],
    "decoder": ["--checkpoint", "g8_decoder@best.ckpt"],
    "full": ["--checkpoint", "g8_full@best.ckpt"],
}
SPEED_SET = "csd_test2"
FAST = ["--singing-only", "--constrain", "--skip-silence", "40", "--precision", "bf16", "--batch-size", "64"]


def speed_runs() -> list[tuple]:
    full = MODELS["full"]
    runs = []
    for batch in (8, 32, 64, 128):
        runs.append((f"decoding/full_all_b{batch}", SPEED_SET, "05", [*full, "--batch-size", str(batch)]))
        runs.append((f"decoding/full_singing_b{batch}", SPEED_SET, "05",
                     [*full, "--singing-only", "--batch-size", str(batch)]))
    for batch in (64, 128):
        runs.append((f"decoding/full_singing_bf16_b{batch}", SPEED_SET, "05",
                     [*full, "--singing-only", "--precision", "bf16", "--batch-size", str(batch)]))
        runs.append((f"decoding/full_all_bf16_b{batch}", SPEED_SET, "05",
                     [*full, "--precision", "bf16", "--batch-size", str(batch)]))
    runs.append(("decoding/full_singing_cpu", SPEED_SET, "05", [*full, "--singing-only", "--device", "cpu"]))
    runs.append(("decoding/full_singing_cpu_int8", SPEED_SET, "05",
                  [*full, "--singing-only", "--device", "cpu", "--precision", "int8"]))
    runs.append(("decoding/full_fast", SPEED_SET, "05", [*full, *FAST]))
    runs.append(("decoding/baseline_singing_b8", SPEED_SET, "05", ["--singing-only"]))
    return runs


def quality_runs() -> list[tuple]:
    runs = []
    for model, options in MODELS.items():
        for test_set in common.TEST_SETS:
            runs.append((f"decoding/{model}_singing", test_set, "05", [*options, "--singing-only"]))
            runs.append((f"decoding/{model}_constrain", test_set, "05", [*options, "--singing-only", "--constrain"]))
    return runs


RUNS = {
    "decoding_speed": speed_runs,
    "decoding_quality": quality_runs,
    "ismir2014": lambda: [(model, "ismir2014_test", "05", options) for model, options in MODELS.items()],
    "basic_pitch": lambda: [("basic_pitch", test_set, "10", []) for test_set in common.TEST_SETS],
}


def python_for(script: str) -> str:
    if script != "10":
        return sys.executable
    folder = common.PROJECT / ".venv-basicpitch"
    return str(folder / "Scripts" / "python.exe") if sys.platform == "win32" else str(folder / "bin" / "python")


def has_data(test_set: str) -> bool:
    try:
        return bool(common.read_split(test_set))
    except (FileNotFoundError, KeyError):
        return False


def log(line: str) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {line}"
    print(line, flush=True)
    with open(PROGRESS, "a", encoding="utf-8") as file:
        file.write(line + "\n")


def run_script(script: str, options: list[str]) -> subprocess.CompletedProcess:
    path = next(common.SCRIPTS.glob(f"{script}_*.py"))
    return subprocess.run([python_for(script), str(path), *options], cwd=common.PROJECT,
                          capture_output=True, text=True, encoding="utf-8", errors="replace")


def run_one(run_name: str, test_set: str, script: str, options: list[str]) -> str:
    out_dir = common.OUTPUTS / run_name / test_set
    if (out_dir / "scores.csv").exists():
        return "skipped"
    steps = [(script, ["--test-set", test_set, "--run-name", run_name, *options]),
             ("06", ["--test-set", test_set, "--run", run_name])]
    for step_script, step_options in steps:
        for attempt in (1, 2):
            result = run_script(step_script, step_options)
            if result.returncode == 0:
                break
            output = result.stdout[-3000:] + "\n" + result.stderr[-6000:]
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "error.txt").write_text(f"{step_script} {' '.join(step_options)}\n\n{output}", encoding="utf-8")
            if any(text in output for text in OOM_TEXT):
                return "oom"
            if attempt == 2:
                return "failed"
            log(f"  retrying {step_script} for {run_name} / {test_set}")
    (out_dir / "error.txt").unlink(missing_ok=True)
    return "done"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run a group of experiments (transcribe + score).")
    parser.add_argument("--group", required=True, choices=list(RUNS))
    parser.add_argument("--dry-run", action="store_true", help="only list the runs")
    args = parser.parse_args(argv)

    runs = RUNS[args.group]()
    if args.dry_run:
        for run_name, test_set, script, options in runs:
            print(f"{script}  {run_name:34s} {test_set:16s} {' '.join(options)}")
        print(f"{len(runs)} runs")
        return

    log(f"group {args.group}: {len(runs)} runs")
    counts = {}
    for i, (run_name, test_set, script, options) in enumerate(runs, start=1):
        if not has_data(test_set):
            status, seconds = "no data", 0.0
        else:
            start = time.perf_counter()
            status = run_one(run_name, test_set, script, options)
            seconds = time.perf_counter() - start
        counts[status] = counts.get(status, 0) + 1
        log(f"[{i}/{len(runs)}] {status:8s} {run_name} / {test_set} ({seconds:.0f} s)")
    log(f"group {args.group} finished: " + ", ".join(f"{n} {status}" for status, n in counts.items()))


if __name__ == "__main__":
    main()
