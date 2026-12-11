"""quick check that 05 and 06 still work, on 2 recordings"""

import importlib
import shutil
import subprocess
import sys

import pytest

common = importlib.import_module("00_common")
RUN = "smoke_test"

pytestmark = [pytest.mark.gpu, pytest.mark.data, pytest.mark.slow]


def run(script, *args):
    path = next(common.SCRIPTS.glob(f"{script}_*.py"))
    subprocess.run([sys.executable, str(path), *args], cwd=common.PROJECT, check=True)


def test_transcribe_and_score_two_recordings():
    try:
        run("05", "--test-set", "csd_test2", "--limit", "2", "--run-name", RUN)
        run("06", "--test-set", "csd_test2", "--run", RUN)
        conp = float(common.average_row(common.OUTPUTS / RUN / "csd_test2" / "scores.csv")["COnP_F1"])
    finally:
        shutil.rmtree(common.OUTPUTS / RUN, ignore_errors=True)
    assert conp > 0.5, f"COnP F1 = {conp:.3f} (expected about 0.7)"
