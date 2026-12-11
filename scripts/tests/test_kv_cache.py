"""tests that decoding without the kv cache gives exactly the same tokens as with it"""

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.slow


def decode(model, pieces, generate):
    import model.ymt3 as ymt3

    original = ymt3.task_cond_dec_generate
    ymt3.task_cond_dec_generate = generate
    try:
        with torch.no_grad():
            tokens, _ = model.inference_file(bsz=2, audio_segments=pieces)
    finally:
        ymt3.task_cond_dec_generate = original
    return np.concatenate(tokens)


def test_same_tokens_with_and_without_cache(transcribe, cpu_model, melody_pieces):
    from model.t5mod_helper import task_cond_dec_generate

    with_cache = decode(cpu_model, melody_pieces, task_cond_dec_generate)
    without_cache = decode(cpu_model, melody_pieces, transcribe.generate_without_cache)
    assert (with_cache > 2).sum() > 20
    assert with_cache.shape == without_cache.shape
    assert np.array_equal(with_cache, without_cache)
