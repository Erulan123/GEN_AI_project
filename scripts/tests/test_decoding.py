"""tests that --singing-only gives the same tokens as the full decoding and that --constrain only lets allowed tokens through"""

import importlib

import numpy as np
import pytest
import torch

common = importlib.import_module("00_common")
PAD = 0


def test_masked_head_blocks_only_the_blocked_ids(transcribe):
    head = torch.nn.Linear(4, 6, bias=False)
    masked = transcribe.MaskedHead(head, allowed_ids=[1, 4], vocab_size=6)
    hidden = torch.randn(2, 3, 4)
    logits, original = masked(hidden), head(hidden)
    assert torch.isinf(logits[..., [0, 2, 3, 5]]).all()
    assert torch.equal(logits[..., [1, 4]], original[..., [1, 4]])
    assert set(logits.argmax(-1).flatten().tolist()) <= {1, 4}


def test_quiet_pieces(transcribe):
    loud = torch.ones(1, 1, 100)
    pieces = torch.cat([loud, loud * 0.1, loud * 0.001, torch.zeros(1, 1, 100)])
    assert transcribe.quiet_pieces(pieces, 40).tolist() == [False, False, True, True]
    assert transcribe.quiet_pieces(torch.zeros(3, 1, 100), 40).tolist() == [False] * 3


@pytest.fixture
def decode(transcribe, cpu_model):
    import model.ymt3 as ymt3
    original = ymt3.task_cond_dec_generate

    def run(pieces, generate):
        ymt3.task_cond_dec_generate = generate
        with torch.no_grad():
            tokens, _ = cpu_model.inference_file(bsz=len(pieces), audio_segments=pieces)
        return np.concatenate(tokens)

    yield run
    ymt3.task_cond_dec_generate = original


def loops(transcribe):
    from model.t5mod_helper import task_cond_dec_generate
    return {"kv_cache": task_cond_dec_generate, "no_kv_cache": transcribe.generate_without_cache}


def same_as_channel(full, one, channel):
    length = one.shape[-1]
    return (one.shape[1] == 1 and np.array_equal(full[:, channel, :length], one[:, 0])
            and (full[:, channel, length:] == PAD).all())


@pytest.mark.slow
@pytest.mark.parametrize("loop", ["kv_cache", "no_kv_cache"])
@pytest.mark.parametrize("channel", [6, common.SINGING_CHANNEL], ids=["brass", "singing"])
def test_one_channel_equals_that_channel(transcribe, decode, melody_pieces, loop, channel):
    generate = loops(transcribe)[loop]
    full = decode(melody_pieces, generate)
    assert full.shape[1] == 13 and (full[:, 6] > 2).sum() > 20
    one = decode(melody_pieces, transcribe.one_channel(generate, channel))
    assert same_as_channel(full, one, channel)


@pytest.mark.slow
@pytest.mark.data
def test_singing_only_on_real_singing(transcribe, cpu_model, decode):
    recording_id, audio_path = transcribe.list_recordings("csd_test2", limit=1)[0]
    pieces = audio_pieces(cpu_model, audio_path)[:4]
    generate = loops(transcribe)["kv_cache"]
    full = decode(pieces, generate)
    singing = decode(pieces, transcribe.one_channel(generate, common.SINGING_CHANNEL))
    assert (singing > 2).sum() > 40, recording_id
    assert same_as_channel(full, singing, common.SINGING_CHANNEL)


def audio_pieces(model, audio_path):
    import torchaudio
    from utils.audio import slice_padded_array

    audio, sr = torchaudio.load(str(audio_path))
    audio = torchaudio.functional.resample(audio.mean(dim=0, keepdim=True), sr, model.audio_cfg["sample_rate"])
    segment = model.audio_cfg["input_frames"]
    return torch.from_numpy(slice_padded_array(audio, segment, segment).astype("float32")).unsqueeze(1)


@pytest.mark.slow
def test_constrained_tokens_are_allowed(transcribe, cpu_model, decode, melody_pieces):
    allowed = set(transcribe.singing_token_ids(cpu_model.task_manager.tokenizer.codec))
    assert 440 in allowed and 441 not in allowed
    head = transcribe.MaskedHead(cpu_model.lm_head, sorted(allowed), cpu_model.task_manager.num_tokens)
    tokens = decode(melody_pieces, transcribe.one_channel(loops(transcribe)["kv_cache"], 6, head))
    assert set(np.unique(tokens).tolist()) - {PAD} <= allowed


@pytest.mark.slow
def test_constrain_needs_singing_only(transcribe, cpu_model):
    with pytest.raises(SystemExit):
        transcribe.set_decoding(cpu_model, constrain=True)
