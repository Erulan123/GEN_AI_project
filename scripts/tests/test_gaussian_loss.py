"""tests the Gaussian time loss of 08 (Jue) on made-up logits, no YourMT3+ needed"""

import pytest
import torch
from torch import nn

VOCAB = 1391           # the size of YourMT3+'s vocabulary does not matter for these tests
SHIFT_MIN, SHIFT_MAX = 3, 208  # 206 shift tokens after PAD, EOS, UNK, as in YourMT3+


@pytest.fixture
def batch():
    """Logits and labels shaped like YourMT3+'s multi-channel decoder: (B, C, N, vocab)."""
    torch.manual_seed(0)
    logits = torch.randn(2, 13, 40, VOCAB)
    labels = torch.randint(1, VOCAB, (2, 13, 40))
    labels[..., :20] = torch.randint(SHIFT_MIN, SHIFT_MAX + 1, (2, 13, 20))  # many shift tokens
    labels[..., -5:] = 0  # padding
    return logits, labels


def test_tiny_sigma_is_yourmt3_loss(train, batch):
    logits, labels = batch
    # YourMT3+'s own loss (ymt3.py, forward)
    official = nn.CrossEntropyLoss(ignore_index=-100)(
        logits.view(-1, VOCAB), labels.masked_fill(labels == 0, -100).view(-1))
    ours = train.gaussian_time_loss(logits, labels, SHIFT_MIN, SHIFT_MAX, sigma=1e-3)
    assert torch.allclose(official, ours, atol=1e-5)


def test_fast_loss_matches_full_targets(train, batch):
    logits, labels = batch
    targets = train.gaussian_targets(labels, VOCAB, SHIFT_MIN, SHIFT_MAX, sigma=2.0)
    per_token = -(targets * nn.functional.log_softmax(logits, dim=-1)).sum(dim=-1)
    slow = per_token[labels != 0].mean()
    assert torch.allclose(slow, train.gaussian_time_loss(logits, labels, SHIFT_MIN, SHIFT_MAX, sigma=2.0), atol=1e-5)


def test_targets_sum_to_one(train, batch):
    _, labels = batch
    targets = train.gaussian_targets(labels, VOCAB, SHIFT_MIN, SHIFT_MAX, sigma=2.0)
    sums = targets.sum(dim=-1)
    assert torch.allclose(sums[labels != 0], torch.tensor(1.0))
    assert torch.all(sums[labels == 0] == 0)  # padding has no target


def test_normal_tokens_stay_one_hot(train):
    labels = torch.tensor([SHIFT_MAX + 10, 1])  # a non-shift token and EOS
    targets = train.gaussian_targets(labels, VOCAB, SHIFT_MIN, SHIFT_MAX, sigma=2.0)
    assert torch.equal(targets, nn.functional.one_hot(labels, VOCAB).float())


def test_peak_at_correct_time_and_cut_at_the_ends(train):
    weights = train.gaussian_weights(torch.tensor([100, SHIFT_MIN]), SHIFT_MIN, SHIFT_MAX, sigma=2.0)
    assert weights[0].argmax() + SHIFT_MIN == 100
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2))  # still 1 when the Gaussian is cut


def test_small_time_error_costs_less(train):
    """The point of the loss: 10 ms off costs less than 50 ms off, which costs less than 500 ms off."""
    def loss_when_model_writes(predicted_id):
        logits = torch.full((1, VOCAB), -10.0)
        logits[0, predicted_id] = 10.0
        return train.gaussian_time_loss(logits, torch.tensor([100]), SHIFT_MIN, SHIFT_MAX, sigma=2.0).item()
    assert loss_when_model_writes(100) < loss_when_model_writes(101) < loss_when_model_writes(105) \
        < loss_when_model_writes(150)


def test_gradient_flows(train, batch):
    logits, labels = batch
    logits = logits.clone().requires_grad_()
    train.gaussian_time_loss(logits, labels, SHIFT_MIN, SHIFT_MAX, sigma=2.0).backward()
    assert logits.grad.abs().sum() > 0


def test_variant_is_decoder_plus_new_loss(train):
    """decoder_gauss differs from decoder only by the loss, so the two runs can be compared."""
    decoder, gauss = train.VARIANTS["decoder"], train.VARIANTS["decoder_gauss"]
    assert gauss["args"] == decoder["args"] and gauss["freeze_encoder"] and gauss["gauss_sigma"] == 2.0
    assert {key: value for key, value in gauss.items() if key not in ("experiment", "gauss_sigma")} \
        == {key: value for key, value in decoder.items() if key != "experiment"}
