"""tests the LoRA and freezing code of 08 on a small made-up model"""

import pytest
import torch
from torch import nn


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.spectrogram = nn.Linear(4, 8)
        self.pre_encoder = nn.Linear(8, 8)
        self.encoder = nn.ModuleDict({"attention": nn.ModuleDict({"self": nn.ModuleDict({"query": nn.Linear(8, 8)})})})
        self.decoder = nn.ModuleDict({"SelfAttention": nn.ModuleDict({"q": nn.Linear(8, 8)}), "ff": nn.Linear(8, 8)})

    def forward(self, x):
        x = self.pre_encoder(self.spectrogram(x))
        x = self.encoder["attention"]["self"]["query"](x)
        return self.decoder["ff"](self.decoder["SelfAttention"]["q"](x))


@pytest.fixture
def toy():
    torch.manual_seed(0)
    return Toy()


def test_add_lora_targets_attention_only(train, toy):
    assert train.add_lora(toy, rank=2) == 2
    trained = [name for name, p in toy.named_parameters() if p.requires_grad]
    assert trained and all(".lora_" in name for name in trained)
    assert isinstance(toy.decoder["ff"], nn.Linear)


def test_lora_starts_as_the_original_model(train, toy):
    x = torch.randn(3, 4)
    before = toy(x)
    train.add_lora(toy, rank=2)
    assert torch.allclose(toy(x), before)


def test_merged_weights_give_the_same_output(train, toy):
    x = torch.randn(3, 4)
    official_keys = set(toy.state_dict())
    train.add_lora(toy, rank=2)
    for module in toy.modules():
        if isinstance(module, train.LoRALinear):
            nn.init.normal_(module.lora_B)
    unmerged = toy(x)

    merged_state = train.merged_state_dict(toy)
    assert set(merged_state) == official_keys
    fresh = Toy()
    fresh.load_state_dict(merged_state)
    assert torch.allclose(fresh(x), unmerged, atol=1e-5)


def test_freeze_encoder(train, toy):
    encoder_weights = sum(p.numel() for name, p in toy.named_parameters()
                          if name.split(".")[0] in ("spectrogram", "pre_encoder", "encoder"))
    assert train.freeze_encoder(toy) == encoder_weights
    for name, parameter in toy.named_parameters():
        assert parameter.requires_grad == name.startswith("decoder")
