"""same as 05 but with the LoRA weights kept separate, to measure what merging them saves"""

import argparse
import importlib
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
common = importlib.import_module("00_common")
PROJECT = common.PROJECT
CHECKPOINTS = common.LOGS / "2024"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Transcribe with unmerged LoRA adapters (the other options go to 05).")
    parser.add_argument("--experiment", required=True, help="a LoRA run of 08, e.g. g8_lora4")
    args, options_for_05 = parser.parse_known_args(argv)

    transcribe = common.load_script("05")
    train = common.load_script("08")
    adapters_path = CHECKPOINTS / args.experiment / "checkpoints" / "lora_adapters.pt"
    adapters = torch.load(adapters_path, map_location="cpu")
    rank = next(value.shape[0] for key, value in adapters.items() if key.endswith("lora_A"))

    load_merged = transcribe.load_model

    def load_unmerged(model, checkpoint=None, precision="fp32", device="cuda", **_):
        if precision != "fp32":
            sys.exit("Unmerged LoRA is only measured in fp32.")
        loaded = load_merged(model, f"{args.experiment}@base.ckpt", precision, device)
        layers = train.add_lora(loaded, rank)
        result = loaded.load_state_dict(adapters, strict=False)
        if result.unexpected_keys or any(".lora_" in key for key in result.missing_keys):
            sys.exit("The LoRA adapters don't match the model.")
        print(f"Unmerged LoRA: rank {rank} on {layers} attention layers")
        return loaded.to(device).eval()

    transcribe.load_model = load_unmerged
    options = ["--checkpoint", f"{args.experiment}@base.ckpt", *options_for_05]
    transcribe.main(options)

    known = transcribe.build_parser().parse_args(options)
    run_name = known.run_name or args.experiment
    info_path = common.OUTPUTS / run_name / known.test_set / "run_info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info["lora"] = {"merged": False, "rank": rank, "adapters": adapters_path.relative_to(PROJECT).as_posix()}
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
