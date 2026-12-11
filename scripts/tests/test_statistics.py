"""tests the statistics of 11 on inputs where we know the answer"""

import numpy as np
import pytest


@pytest.fixture(scope="module")
def statistics():
    import importlib
    return importlib.import_module("00_common").load_script("11")


def test_bootstrap_ci_contains_the_mean_and_is_repeatable(statistics):
    values = np.random.default_rng(1).normal(0.7, 0.1, size=50)
    low, high = statistics.bootstrap_ci(values)
    assert low < values.mean() < high
    standard_error = values.std(ddof=1) / np.sqrt(len(values))
    assert high - low == pytest.approx(2 * 1.96 * standard_error, rel=0.15)
    assert statistics.bootstrap_ci(values) == (low, high)


def test_bootstrap_ci_of_constant_values(statistics):
    assert statistics.bootstrap_ci(np.full(10, 0.5)) == (0.5, 0.5)


def test_holm(statistics):
    assert statistics.holm([0.04, 0.01, 0.02]) == pytest.approx([0.04, 0.03, 0.04])
    assert statistics.holm([0.5, 0.6]) == pytest.approx([1.0, 1.0])


def test_paired_test(statistics):
    a = np.linspace(0.5, 0.9, 20)
    assert statistics.paired_test(a, a.copy()) == 1.0
    assert statistics.paired_test(a + 0.05, a) < 0.001
