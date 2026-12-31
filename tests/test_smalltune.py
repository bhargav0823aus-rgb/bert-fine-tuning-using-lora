import pytest
import torch
from torch import nn
from transformers import BertConfig, BertModel

from smalltune.evaluate import share_in_few_directions
from smalltune.lora import LoRA, add_lora, learnable, save_small
from smalltune.model import build


def tiny():
    torch.manual_seed(0)
    return BertModel(BertConfig(vocab_size=50, hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32))


IDS, REAL = torch.randint(1, 50, (3, 7)), torch.ones(3, 7, dtype=torch.long)


def test_at_the_start_nothing_changes():
    layer, x = nn.Linear(6, 4), torch.randn(5, 6)
    assert torch.equal(LoRA(layer, r=2)(x), layer(x))


def test_correction_by_hand():
    layer = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        layer.weight.copy_(torch.eye(2))
    lora = LoRA(layer, r=1, scale=2, drop=0.0)
    with torch.no_grad():
        lora.A.copy_(torch.tensor([[1.0], [0.0]])), lora.B.copy_(torch.tensor([[0.0, 3.0]]))
    assert lora(torch.tensor([[1.0, 5.0]])).tolist() == [[1.0, 5.0 + 1 * 3 * 2]]


def test_merging_gives_the_same_answers_and_can_be_undone():
    lora, x = LoRA(nn.Linear(8, 6), r=3).eval(), torch.randn(4, 8)
    with torch.no_grad():
        lora.B.normal_()
    before, weight = lora(x), lora.layer.weight.clone()
    lora.merge(), lora.merge()  # merging twice must not add the correction twice
    assert torch.allclose(lora(x), before, atol=1e-5) and torch.allclose(lora.layer(x), before, atol=1e-5)
    lora.unmerge()
    assert torch.allclose(lora.layer.weight, weight, atol=1e-6)


@pytest.mark.parametrize("method, expected", [("frozen", 34), ("lora", 34 + 2 * 2 * 2 * 16 * 4), ("full", None)])
def test_only_the_right_numbers_learn(method, expected):
    model = build(method, r=4, body=tiny())
    count = sum(p.numel() for p in learnable(model).values())
    assert count == (expected or sum(p.numel() for p in model.parameters()))


def test_training_changes_the_correction_and_not_bert(tmp_path):
    model = build("lora", r=2, body=tiny())
    frozen = {n: p.clone() for n, p in model.named_parameters() if not p.requires_grad}
    step, y = torch.optim.Adam(learnable(model).values(), 0.01), torch.tensor([0, 1, 0])
    for _ in range(60):
        loss = nn.functional.cross_entropy(model(IDS, REAL), y)
        step.zero_grad()
        loss.backward()
        step.step()
    assert loss < 0.1 and all(torch.equal(p, frozen[n]) for n, p in model.named_parameters() if n in frozen)
    save_small(model, tmp_path / "small.pt")
    assert set(torch.load(tmp_path / "small.pt")) == set(learnable(model))


def test_a_wrong_layer_name_is_reported():
    with pytest.raises(ValueError, match="nothing_like_this"):
        add_lora(tiny(), names=("nothing_like_this",))


def test_share_in_few_directions():
    a, b = torch.randn(20, 2), torch.randn(2, 20)
    share = share_in_few_directions(torch.zeros(20, 20), a @ b, ranks=(1, 2, 4))
    assert share[1] < 1 and share[2] == share[4] == 1
