"""downloads our 4 fine-tuned models so you don't have to train them"""

import argparse
import hashlib
import importlib
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
common = importlib.import_module("00_common")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Download our fine-tuned weights from the Hugging Face Hub.")
    parser.add_argument("--repo", required=True, help="<user>/<name> on the Hub")
    args = parser.parse_args(argv)
    if not common.LOGS.exists():
        sys.exit("yourmt3/ is missing: run scripts/01_setup_yourmt3.py first.")

    from huggingface_hub import hf_hub_download

    sums_path = Path(hf_hub_download(args.repo, "SHA256SUMS"))
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        expected, name = line.split()
        downloaded = Path(hf_hub_download(args.repo, name))
        if sha256(downloaded) != expected:
            sys.exit(f"{name}: checksum doesn't match. Delete the Hugging Face cache and try again.")
        experiment = name.split("/")[0]
        target = common.LOGS / "2024" / experiment / "checkpoints" / "best.ckpt"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(downloaded, target)
        print(f"  {name}: OK -> {common.relative(target)}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


if __name__ == "__main__":
    main()
