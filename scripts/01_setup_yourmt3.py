"""downloads the YourMT3+ code at the version we use and only the two checkpoints we need"""

import importlib
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
common = importlib.import_module("00_common")
PROJECT, YOURMT3 = common.PROJECT, common.YOURMT3

REPO_URL = "https://huggingface.co/spaces/mimbres/YourMT3"
COMMIT = "5e66c1ea173a8186e0d20432b841d3180cc015b5"

CHECKPOINTS = {
    "main": f"amt/logs/2024/{common.MAIN_EXPERIMENT}/checkpoints/last.ckpt",
    "small": "amt/logs/2024/ptf_all_cross_rebal5_mirst_xk2_edr005_attend_c_full_plus_b100/checkpoints/model.ckpt",
}

NO_CHECKPOINTS = {**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"}


def git(*args: str, cwd: Path = YOURMT3) -> str:
    result = subprocess.run(["git", "-c", "core.longpaths=true", *args], cwd=cwd, env=NO_CHECKPOINTS,
                            capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"git {args[0]} failed:\n{result.stderr.strip()}")
    return result.stdout.strip()


def is_downloaded(checkpoint: Path) -> bool:
    return checkpoint.exists() and checkpoint.stat().st_size > 1_000_000


def main() -> None:
    if not YOURMT3.exists():
        print("Cloning YourMT3+ (code only)...")
        git("clone", REPO_URL, str(YOURMT3), cwd=PROJECT)
        git("checkout", COMMIT)

    commit = git("rev-parse", "HEAD")
    if commit != COMMIT:
        sys.exit(f"yourmt3/ is at commit {commit[:7]}, but we use {COMMIT[:7]}.\n"
                 f"Fix: cd yourmt3 && git checkout {COMMIT}")
    print(f"Code: commit {COMMIT[:7]}  OK")

    for name, relative_path in CHECKPOINTS.items():
        checkpoint = YOURMT3 / relative_path
        if not is_downloaded(checkpoint):
            print(f"Downloading the {name} checkpoint...")
            git("lfs", "pull", "--include", relative_path)
        print(f"Checkpoint {name}: {checkpoint.stat().st_size / 2**20:.0f} MB  OK")

    subprocess.run([sys.executable, "-W", "ignore", "-c", "from model.ymt3 import YourMT3"],
                   cwd=YOURMT3 / "amt" / "src", check=True)
    print("Model code imports  OK\n\nYourMT3+ is ready in yourmt3/")


if __name__ == "__main__":
    main()
