"""shared paths, test sets and small helpers that the other scripts use"""

from __future__ import annotations

import csv
import importlib.util
import random
from pathlib import Path
from types import ModuleType

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
SCRIPTS = PROJECT / "scripts"
YOURMT3 = PROJECT / "yourmt3"
YOURMT3_SRC = YOURMT3 / "amt" / "src"
LOGS = YOURMT3 / "amt" / "logs"
DATA = PROJECT / "data"
RAW = DATA / "raw"
SPLITS = DATA / "splits"
LABELS = DATA / "processed" / "labels"
OUTPUTS = PROJECT / "outputs"


MAIN_EXPERIMENT = "mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b36_nops"
MAIN_CHECKPOINT = f"{MAIN_EXPERIMENT}@last.ckpt"

TEST_SETS = {
    "n20emv2_test": "test 1: N20EMv2, 18 songs by amateur singers never trained on",
    "csd_test2": "test 2: CSD English songs 41-50, the training singer, new songs",
    "csd_test3": "test 3: CSD Korean songs, a language never trained on (kr039 excluded)",
    "tonas_test": "test 4: TONAS, 72 flamenco recordings",
    "opencpop_test": "extra: Opencpop's 5 official test songs (206 clips), Mandarin pop",
    "ismir2014_test": "benchmark: ISMIR2014 (Molina et al.), 38 melodies by untrained singers, 14 of them children",
}
VALID_SET = "n20emv2_valid"

SINGING_PROGRAM = 100
SINGING_PROGRAMS = [65, 100]
SINGING_CHANNEL = 11
SINGING_RANGE = (36, 84)


def load_script(number: str) -> ModuleType:
    path = next(SCRIPTS.glob(f"{number}_*.py"))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def relative(path: Path) -> str:
    return Path(path).relative_to(PROJECT).as_posix()


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def split_test_set(test_set: str) -> tuple[str, str]:
    dataset, split = test_set.split("_", 1)
    return dataset, split


def read_split(test_set: str) -> list[dict]:
    dataset, split = split_test_set(test_set)
    return [row for row in read_csv(SPLITS / f"{dataset}.csv") if row["split"] == split]


def clean_notes(notes) -> np.ndarray:
    notes = np.array(notes, dtype=float).reshape(-1, 3)
    notes = notes[notes[:, 1] > notes[:, 0]]
    return notes[np.argsort(notes[:, 0], kind="stable")]


def read_notes(path: Path) -> np.ndarray:
    return clean_notes([[row["onset_s"], row["offset_s"], row["midi_pitch"]] for row in read_csv(path)])


def average_row(scores_csv: Path) -> dict:
    return read_csv(scores_csv)[-1]


def recording_rows(scores_csv: Path) -> list[dict]:
    return read_csv(scores_csv)[:-1]


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    try:
        import pytorch_lightning as pl
        pl.seed_everything(seed, workers=True)
    except ImportError:
        pass


if __name__ == "__main__":
    for name in ("PROJECT", "YOURMT3", "LOGS", "RAW", "SPLITS", "LABELS", "OUTPUTS"):
        path = globals()[name]
        print(f"{name:8} {path}  {'(exists)' if path.exists() else '(not created yet)'}")
    print("Test sets:", ", ".join(TEST_SETS))
