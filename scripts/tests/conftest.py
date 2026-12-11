"""shared pytest setup, skips the tests that need the model, a gpu or the data when they are missing"""

import importlib

import pytest

common = importlib.import_module("00_common")


def pytest_runtest_setup(item):
    marks = {mark.name for mark in item.iter_markers()}
    if "slow" in marks and not (common.YOURMT3_SRC / "model").exists():
        pytest.skip("needs yourmt3/ (run scripts/01_setup_yourmt3.py)")
    if "data" in marks and not (common.SPLITS / "csd.csv").exists():
        pytest.skip("needs the datasets (run scripts 02-04)")
    if "gpu" in marks:
        import torch
        if not torch.cuda.is_available():
            pytest.skip("needs an NVIDIA GPU")


@pytest.fixture(scope="session")
def labels():
    return common.load_script("04")


@pytest.fixture(scope="session")
def scoring():
    return common.load_script("06")


@pytest.fixture(scope="session")
def train():
    return common.load_script("08")


@pytest.fixture(scope="session")
def transcribe():
    return common.load_script("05")


@pytest.fixture(scope="session")
def cpu_model(transcribe):
    return transcribe.load_model("main", device="cpu")


@pytest.fixture(scope="session")
def melody_pieces(cpu_model):
    import numpy as np
    import torch

    sample_rate, length = cpu_model.audio_cfg["sample_rate"], cpu_model.audio_cfg["input_frames"]
    time = np.arange(length) / sample_rate
    pieces = []
    for melody in ([60, 62, 64, 65], [55, 57, 59, 60]):
        pitch = np.array(melody, dtype=float)[np.minimum((time / 0.5).astype(int), 3)]
        pitch += 0.3 * np.sin(2 * np.pi * 5.5 * time)
        f0 = 440 * 2 ** ((pitch - 69) / 12)
        phase = 2 * np.pi * np.cumsum(f0) / sample_rate
        sound = np.zeros(length)
        for harmonic in range(1, 13):
            f = harmonic * f0
            vowel = 1 + 4 * np.exp(-(((f - 700) / 150) ** 2)) + 3 * np.exp(-(((f - 1200) / 200) ** 2))
            sound += vowel / harmonic * np.sin(harmonic * phase)
        fade = np.minimum(1, np.minimum((time % 0.5) / 0.03, (0.5 - time % 0.5) / 0.05))
        pieces.append(0.2 * sound / np.abs(sound).max() * fade)
    return torch.tensor(np.array(pieces), dtype=torch.float32).unsqueeze(1)
