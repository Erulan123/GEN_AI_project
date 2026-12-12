"""fine-tunes YourMT3+ on our data with LoRA, decoder only (optionally with the Gaussian time loss) or full fine-tuning"""

import argparse
import importlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
common = importlib.import_module("00_common")
PROJECT, YOURMT3, YOURMT3_SRC, LOGS = common.PROJECT, common.YOURMT3, common.YOURMT3_SRC, common.LOGS
load_script = common.load_script

sys.path.insert(0, str(YOURMT3_SRC))

REAL_RUN = ["-it", "10000", "-se", "8000", "-bsz", "2", "4", "-ps", "0", "0"]
SAVE_EVERY = 2000

VARIANTS = {
    "lora4": {"dataset": "g8", "experiment": "g8_lora4", "lora_rank": 4,
              "args": REAL_RUN + ["-o", "AdamW", "-lr", "2e-4"]},
    "lora16": {"dataset": "g8", "experiment": "g8_lora16", "lora_rank": 16,
               "args": REAL_RUN + ["-o", "AdamW", "-lr", "2e-4"]},
    "decoder": {"dataset": "g8", "experiment": "g8_decoder", "lora_rank": None, "freeze_encoder": True,
                "args": REAL_RUN + ["-lr", "1e-4"]},
    # Jue: same as "decoder", only the loss differs, so the two runs can be compared directly
    "decoder_gauss": {"dataset": "g8", "experiment": "g8_decoder_gauss", "lora_rank": None, "freeze_encoder": True,
                      "gauss_sigma": 2.0, "args": REAL_RUN + ["-lr", "1e-4"]},
    "full": {"dataset": "g8", "experiment": "g8_full", "lora_rank": None,
             "args": REAL_RUN + ["-lr", "1e-4"]},
    "overfit": {"dataset": "csd_debug", "experiment": "csd_overfit", "lora_rank": None, "output": "overfit_test",
                "args": ["-e", "50", "-se", "200", "-bsz", "2", "4", "-lr", "1e-4", "-ps", "0", "0"]},
}
QUICK = ["-e", "1", "-se", "128"]
SEED = 1234


def model_args() -> list[str]:
    args = load_script("05").MODELS["main"]["args"][1:]
    i = args.index("-pr")
    return args[:i] + args[i + 2:]


def yourmt3_parser() -> argparse.ArgumentParser:
    source = (YOURMT3_SRC / "train.py").read_text(encoding="utf-8")
    marker = "args = parser.parse_args()"
    if marker not in source:
        sys.exit(f"YourMT3+'s train.py has no line '{marker}': is yourmt3/ at the commit pinned in 01?")
    namespace = {}
    exec(source.split(marker)[0], namespace)
    return namespace["parser"]


ATTENTION = re.compile(r"(attention\.self\.(query|key|value)|attention\.output\.dense|Attention\.[qkvo])$")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.lora_A.T @ self.lora_B.T) * self.scale

    def merged_weight(self) -> torch.Tensor:
        return self.base.weight + (self.lora_B @ self.lora_A) * self.scale


def add_lora(model: nn.Module, rank: int) -> int:
    for parameter in model.parameters():
        parameter.requires_grad = False
    targets = [name for name, module in model.named_modules()
               if isinstance(module, nn.Linear) and ATTENTION.search(name)]
    for name in targets:
        parent, _, child = name.rpartition(".")
        layer = model.get_submodule(name)
        setattr(model.get_submodule(parent), child, LoRALinear(layer, rank, alpha=rank))
    return len(targets)


ENCODER_PARTS = ("spectrogram", "pre_encoder", "encoder")


def freeze_encoder(model: nn.Module) -> int:
    frozen = 0
    for name, parameter in model.named_parameters():
        if name.split(".")[0] in ENCODER_PARTS:
            parameter.requires_grad = False
            frozen += parameter.numel()
    return frozen


# Gaussian time loss (Jue). YourMT3+ trains with one-hot cross-entropy, so a note start 10 ms off costs as
# much as one 500 ms off. For the 206 "shift" (time) tokens only, the target becomes a Gaussian over the
# neighbouring shift ids (sigma in 10 ms steps, summing to 1): loss = -sum(target * log_softmax(logits)).
# Other tokens stay one-hot, pad stays ignored; with a tiny sigma it is exactly YourMT3+'s loss.

PAD_ID = 0


def gaussian_weights(labels: torch.Tensor, shift_min: int, shift_max: int, sigma: float) -> torch.Tensor:
    ids = torch.arange(shift_min, shift_max + 1, device=labels.device)
    distance = (ids[None, :] - labels[:, None]).float()
    weights = torch.exp(-0.5 * (distance / sigma) ** 2)
    return weights / weights.sum(dim=-1, keepdim=True)


def gaussian_targets(labels: torch.Tensor, vocab_size: int, shift_min: int, shift_max: int,
                     sigma: float) -> torch.Tensor:
    flat = labels.reshape(-1)
    targets = nn.functional.one_hot(flat.clamp(min=0), vocab_size).float()
    rows = ((flat >= shift_min) & (flat <= shift_max)).nonzero().squeeze(1)
    shift_ids = torch.arange(shift_min, shift_max + 1, device=labels.device)
    targets[rows] = 0.0
    targets[rows[:, None], shift_ids[None, :]] = gaussian_weights(flat[rows], shift_min, shift_max, sigma)
    targets[flat == PAD_ID] = 0.0
    return targets.reshape(*labels.shape, vocab_size)


def gaussian_time_loss(logits: torch.Tensor, labels: torch.Tensor, shift_min: int, shift_max: int,
                       sigma: float) -> torch.Tensor:
    log_probs = nn.functional.log_softmax(logits.float(), dim=-1).reshape(-1, logits.size(-1))
    labels = labels.reshape(-1)
    keep = labels != PAD_ID
    log_probs, labels = log_probs[keep], labels[keep]

    token_loss = -log_probs.gather(1, labels[:, None]).squeeze(1)
    rows = ((labels >= shift_min) & (labels <= shift_max)).nonzero().squeeze(1)
    if rows.numel():
        weights = gaussian_weights(labels[rows], shift_min, shift_max, sigma)
        shift_log_probs = log_probs[rows][:, shift_min:shift_max + 1]
        token_loss[rows] = -(weights * shift_log_probs).sum(dim=-1)
    return token_loss.mean()


def use_gaussian_time_loss(model: nn.Module, sigma: float) -> tuple[int, int]:
    # wraps model.forward instead of editing YourMT3+'s files: Lightning's training_step uses its ["loss"]
    shift_min, shift_max = model.task_manager.tokenizer.codec.event_type_range("shift")
    original_forward = model.forward

    def forward(x, target_tokens, **kwargs):
        output = original_forward(x, target_tokens, **kwargs)
        labels = target_tokens.squeeze(1) if target_tokens.shape[1] == 1 else target_tokens
        output["loss"] = gaussian_time_loss(output["logits"], labels, shift_min, shift_max, sigma)
        return output

    model.forward = forward
    print(f"Gaussian time loss: shift ids {shift_min}-{shift_max}, sigma {sigma} steps ({10 * sigma:g} ms)")
    return shift_min, shift_max


def make_batchnorm_freezer():
    import pytorch_lightning as pl

    class FreezeBatchNorm(pl.Callback):
        def on_train_batch_start(self, trainer, model, *args):
            for module in model.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    module.eval()

    return FreezeBatchNorm()


def merged_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            state[f"{name}.weight"] = module.merged_weight().detach().cpu()
            if f"{name}.base.bias" in state:
                state[f"{name}.bias"] = state.pop(f"{name}.base.bias")
            for key in ("base.weight", "lora_A", "lora_B"):
                del state[f"{name}.{key}"]
    return state


def make_saver(folder: Path, every: int | None, official_keys: set[str]):
    import pytorch_lightning as pl

    def save(model, name):
        state = merged_state_dict(model)
        if set(state) != official_keys:
            sys.exit(f"{name}: the saved weights don't have the official layout")
        torch.save({"state_dict": state}, folder / name)

    class SaveMerged(pl.Callback):
        def on_train_batch_end(self, trainer, model, *args):
            step = trainer.global_step
            if every and step % every == 0 and not (folder / f"step{step}.ckpt").exists():
                save(model, f"step{step}.ckpt")

        def on_train_end(self, trainer, model):
            save(model, "last.ckpt")
            adapters = {key: value.detach().cpu() for key, value in model.state_dict().items() if ".lora_" in key}
            if adapters:
                torch.save(adapters, folder / "lora_adapters.pt")

    return SaveMerged()


def save_log(lightning_csv: Path, out_csv: Path) -> None:
    by_step = {}
    for row in common.read_csv(lightning_csv):
        entry = by_step.setdefault(int(row["step"]), {"step": int(row["step"])})
        if row["train_loss_step"]:
            entry.update(epoch=int(row["epoch"]), train_loss=float(row["train_loss_step"]))
        learning_rate = next((v for k, v in row.items() if k.startswith("lr-") and v), None)
        if learning_rate:
            entry["learning_rate"] = float(learning_rate)
    rows = [entry for entry in by_step.values() if "train_loss" in entry]
    common.write_csv(out_csv, rows, ["step", "epoch", "train_loss", "learning_rate"])


def validate(experiment: str, checkpoints: list[Path], run_prefix: str, limit: int | None = None) -> list[dict]:
    rows = []
    for checkpoint in checkpoints:
        run = f"{run_prefix}/{checkpoint.stem}"
        transcribe = [sys.executable, "scripts/05_transcribe.py", "--test-set", common.VALID_SET,
                      "--checkpoint", f"{experiment}@{checkpoint.name}", "--run-name", run]
        subprocess.run(transcribe + (["--limit", str(limit)] if limit else []), cwd=PROJECT, check=True)
        subprocess.run([sys.executable, "scripts/06_score.py", "--test-set", common.VALID_SET, "--run", run],
                       cwd=PROJECT, check=True)
        average = common.average_row(common.OUTPUTS / run / common.VALID_SET / "scores.csv")
        rows.append({"checkpoint": checkpoint.name,
                     **{f"{metric}_F1": round(float(average[f"{metric}_F1"]), 4) for metric in ("COn", "COnP", "COnPOff")}})
    return rows


def prepare_run(experiment: str, out_dir: Path) -> Path:
    official = LOGS / "2024" / common.MAIN_EXPERIMENT / "checkpoints" / "last.ckpt"
    checkpoints = LOGS / "2024" / experiment / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    if not (checkpoints / "base.ckpt").exists():
        shutil.copy(official, checkpoints / "base.ckpt")
    for old_run in [*checkpoints.glob("step*.ckpt"), *checkpoints.glob("last*.ckpt"),
                    checkpoints / "best.ckpt", checkpoints / "lora_adapters.pt"]:
        old_run.unlink(missing_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old_output in ("train_log.csv", "valid_scores.csv", "run_info.json"):
        (out_dir / old_output).unlink(missing_ok=True)
    for old_folder in ("valid", "lightning"):
        shutil.rmtree(out_dir / old_folder, ignore_errors=True)
    return checkpoints


def train(variant: dict, experiment: str, train_args: list[str], checkpoints: Path, out_dir: Path,
          save_every: int | None) -> dict:
    os.chdir(YOURMT3_SRC)
    from config.config import shared_cfg
    shared_cfg["PATH"]["data_home"] = str(YOURMT3 / "data")
    shared_cfg["WANDB"]["save_dir"] = str(LOGS)
    shared_cfg["TRAINER"]["log_every_n_steps"] = 5
    shared_cfg["TRAINER"]["limit_val_batches"] = 0
    shared_cfg["CHECKPOINT"].update(dirpath=str(checkpoints), monitor=None, save_top_k=0, save_last=False)
    shared_cfg["DATAIO"].update(num_workers=0, prefetch_factor=None, persistent_workers=False)

    from config.data_presets import data_preset_single_cfg
    from model.init_train import initialize_trainer, update_config
    from model.ymt3 import YourMT3
    from pytorch_lightning.loggers import CSVLogger
    from utils.data_modules import AMTDataModule
    from utils.task_manager import TaskManager

    args = yourmt3_parser().parse_args([f"{experiment}@base.ckpt", "-p", "2024", "-d", variant["dataset"],
                                        *model_args(), *train_args, "-wb", "disabled"])
    shared_cfg["BSZ"]["train_sub"], shared_cfg["BSZ"]["train_local"] = args.train_batch_size
    torch.set_float32_matmul_precision("high")

    trainer, _, dir_info, cfg = initialize_trainer(args, stage="train")
    trainer.logger = CSVLogger(save_dir=str(out_dir), name="", version="lightning")
    cfg, audio_cfg, model_cfg = update_config(args, cfg, stage="train")

    preset = data_preset_single_cfg[args.data_preset]
    data_preset = {"presets": [args.data_preset], "eval_vocab": preset["eval_vocab"]}
    task_manager = TaskManager(task_name=args.task, max_shift_steps=int(cfg["TOKENIZER"]["max_shift_steps"]))
    data = AMTDataModule(data_preset_multi=data_preset, task_manager=task_manager,
                         train_num_samples_per_epoch=args.train_num_samples_per_epoch,
                         audio_cfg=audio_cfg, **cfg["AUGMENTATION"])
    model = YourMT3(audio_cfg=audio_cfg, model_cfg=model_cfg, shared_cfg=cfg, pretrained=args.pretrained,
                    optimizer_name=args.optimizer, scheduler_name=args.scheduler.lower(),
                    base_lr=float(args.base_learning_rate), max_steps=int(args.max_steps),
                    task_manager=task_manager, eval_vocab=data_preset["eval_vocab"], eval_drum_vocab=None)

    state_dict = torch.load(dir_info["last_ckpt_path"], map_location="cpu", weights_only=False)["state_dict"]
    result = model.load_state_dict(state_dict, strict=False)
    print(f"Loaded the official weights: {len(result.missing_keys)} missing, {len(result.unexpected_keys)} unexpected")
    if result.missing_keys or result.unexpected_keys:
        sys.exit("The model settings don't match the checkpoint. Check the settings taken from 05.")
    official_keys = set(model.state_dict())

    lora_layers = add_lora(model, variant["lora_rank"]) if variant["lora_rank"] else 0
    encoder_frozen = variant.get("freeze_encoder", False)
    if encoder_frozen:
        print(f"Encoder side frozen: {freeze_encoder(model):,} weights")
    if variant.get("gauss_sigma"):
        use_gaussian_time_loss(model, variant["gauss_sigma"])
    trained = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"LoRA layers: {lora_layers}. Trained parameters: {trained:,} of {total:,} ({100 * trained / total:.2f}%)")

    trainer.callbacks.append(make_saver(checkpoints, save_every, official_keys))
    if lora_layers or encoder_frozen:
        trainer.callbacks.append(make_batchnorm_freezer())

    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    trainer.fit(model, datamodule=data)
    minutes = (time.perf_counter() - start) / 60
    numbers = {"lora_layers": lora_layers, "encoder_frozen": encoder_frozen, "trained_parameters": trained,
               "total_parameters": total, "steps": trainer.global_step, "epochs": trainer.current_epoch,
               "training_minutes": round(minutes, 1),
               "peak_gpu_memory_MB": round(torch.cuda.max_memory_allocated() / 2**20)}
    save_log(out_dir / "lightning" / "metrics.csv", out_dir / "train_log.csv")
    shutil.rmtree(out_dir / "lightning")
    del model, trainer, data
    torch.cuda.empty_cache()
    return numbers


def choose_best(experiment: str, checkpoints: Path, out_dir: Path, run_prefix: str, quick: bool) -> dict:
    candidates = sorted(checkpoints.glob("step*.ckpt"), key=lambda path: int(path.stem[4:])) \
        or [checkpoints / "last.ckpt"]
    rows = validate(experiment, candidates, run_prefix, limit=2 if quick else None)
    common.write_csv(out_dir / "valid_scores.csv", rows)
    best = max(rows, key=lambda row: row["COnP_F1"])
    shutil.copy(checkpoints / best["checkpoint"], checkpoints / "best.ckpt")
    for candidate in candidates:
        if candidate.name.startswith("step"):
            candidate.unlink()
    for row in rows:
        print(f"  {row['checkpoint']}: COnP F1 {row['COnP_F1']:.3f}")
    print(f"Best: {best['checkpoint']} -> best.ckpt")
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune YourMT3+.")
    parser.add_argument("--variant", required=True, choices=list(VARIANTS))
    parser.add_argument("--quick", action="store_true", help="32 steps, only to check that everything runs")
    parser.add_argument("--seed", type=int, default=SEED, help=f"random seed (default: {SEED})")
    cli = parser.parse_args()
    name, variant = cli.variant, VARIANTS[cli.variant]

    import torch._dynamo
    os.environ["TORCHDYNAMO_DISABLE"] = "1"
    torch._dynamo.config.disable = True
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    os.environ["PYTHONIOENCODING"] = "utf-8"
    common.set_seed(cli.seed)

    experiment = variant["experiment"] + ("_quick" if cli.quick else "")
    output_name = variant.get("output", name)
    out_dir = common.OUTPUTS / ("quick_checks" if cli.quick else "") / output_name
    train_args = variant["args"] + (QUICK if cli.quick else [])

    checkpoints = prepare_run(experiment, out_dir)
    save_every = SAVE_EVERY if variant["dataset"] == "g8" and not cli.quick else None
    numbers = train(variant, experiment, train_args, checkpoints, out_dir, save_every)

    best = None
    if variant["dataset"] == "g8":
        run_prefix = f"{'quick_checks/' if cli.quick else ''}{output_name}/valid"
        best = choose_best(experiment, checkpoints, out_dir, run_prefix, cli.quick)

    info = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "variant": name,
        "quick_check": cli.quick,
        "dataset": variant["dataset"],
        "start_checkpoint": "YPTF.MoE+Multi (noPS), official",
        "train_args": train_args,
        "seed": cli.seed,
        "lora_rank": variant["lora_rank"],
        "gauss_sigma_steps": variant.get("gauss_sigma"),
        **numbers,
        "gpu": torch.cuda.get_device_name(0),
        "checkpoint": (checkpoints / "last.ckpt").relative_to(PROJECT).as_posix(),
        "best_checkpoint": best,
    }
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"\nDone: {numbers['steps']} steps in {numbers['training_minutes']} min, "
          f"peak GPU memory {numbers['peak_gpu_memory_MB']} MB. Results: {out_dir.relative_to(PROJECT).as_posix()}/")


if __name__ == "__main__":
    main()
