"""uploads our 4 fine-tuned models to the Hugging Face Hub"""

import argparse
import hashlib
import importlib
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
common = importlib.import_module("00_common")

MODELS = {
    "lora4": "LoRA rank 4 on the attention layers (encoder and decoder)",
    "lora16": "LoRA rank 16 on the attention layers (encoder and decoder)",
    "decoder": "decoder only: the encoder is frozen",
    "full": "full fine-tune: every weight is trained",
}
STAGING = common.PROJECT / "weights_upload"
GITHUB = "https://github.com/Erulan123/MSGAI_Project_G8"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def scores_table() -> str:
    runs = ["baseline", *MODELS]
    lines = ["| Test set | " + " | ".join(runs) + " |", "|---" * (len(runs) + 1) + "|"]
    for test_set in common.TEST_SETS:
        cells = []
        for run in runs:
            path = common.OUTPUTS / run / test_set / "scores.csv"
            cells.append(f"{float(common.average_row(path)['COnP_F1']):.3f}" if path.exists() else "-")
        lines.append(f"| {test_set} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def model_card(checksums: dict[str, str]) -> str:
    models = "\n".join(f"- `g8_{name}/best.ckpt`: {description}" for name, description in MODELS.items())
    sums = "\n".join(f"    {digest}  {name}" for name, digest in checksums.items())
    return f"""---
license: cc-by-nc-sa-4.0
tags: [music-transcription, singing-voice, midi, yourmt3]
---

# YourMT3+ fine-tuned for singing transcription (MSGAI 2026, Group 8)

Four fine-tunes of YourMT3+ `YPTF.MoE+Multi (noPS)` (Chang et al. 2024) that turn solo singing
into MIDI notes. Code, training details and the full evaluation: {GITHUB}

{models}

All four use the official YourMT3+ layout (LoRA is merged into the weights), so they load
exactly like the original checkpoint.

## Use

```bash
git clone {GITHUB} && cd MSGAI_Project_G8      # then the setup steps of its README
.venv/Scripts/python.exe scripts/01_setup_yourmt3.py
.venv/Scripts/python.exe tools/download_weights.py --repo <this repository>
.venv/Scripts/python.exe scripts/05_transcribe.py --test-set csd_test2 --checkpoint g8_full@best.ckpt --run-name full
```

## Training data

The training splits of the Children's Song Dataset (CSD, English songs 1-40) and N20EMv2
(123 songs), made by `scripts/03_make_splits.py`. Nothing from the test sets.

## Results (COnP F1: onset within 50 ms and pitch within 50 cents)

{scores_table()}

## Licence and intended use

Research and teaching, non-commercial. The weights are derived from YourMT3+ (Apache 2.0) and
trained on CSD (CC BY-NC-SA 4.0) and N20EMv2 (CC BY-SA 4.0); because of the non-commercial,
share-alike training data we release them under CC BY-NC-SA 4.0. They were trained and tested
only on solo singing; on other music they are not expected to work.

## Checksums (sha256)

{sums}
"""


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Upload our fine-tuned weights to the Hugging Face Hub.")
    parser.add_argument("--repo", required=True, help="<user>/<name> on the Hub")
    parser.add_argument("--dry-run", action="store_true", help="only prepare weights_upload/")
    args = parser.parse_args(argv)

    STAGING.mkdir(exist_ok=True)
    checksums = {}
    for name in MODELS:
        source = common.LOGS / "2024" / f"g8_{name}" / "checkpoints" / "best.ckpt"
        if not source.exists():
            sys.exit(f"{common.relative(source)} is missing: train it with 08 first.")
        target = STAGING / f"g8_{name}" / "best.ckpt"
        target.parent.mkdir(exist_ok=True)
        if not target.exists() or target.stat().st_size != source.stat().st_size:
            shutil.copy2(source, target)
        checksums[f"g8_{name}/best.ckpt"] = sha256(target)
        print(f"  g8_{name}/best.ckpt  {target.stat().st_size / 2**20:.0f} MB")
    (STAGING / "SHA256SUMS").write_text("".join(f"{d}  {n}\n" for n, d in checksums.items()), encoding="utf-8")
    (STAGING / "README.md").write_text(model_card(checksums), encoding="utf-8")
    print(f"Prepared {common.relative(STAGING)}/")

    if args.dry_run:
        return
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(args.repo, repo_type="model", exist_ok=True)
    api.upload_folder(folder_path=str(STAGING), repo_id=args.repo, repo_type="model",
                      commit_message="G8 fine-tuned YourMT3+ weights")
    print(f"Uploaded: https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()
