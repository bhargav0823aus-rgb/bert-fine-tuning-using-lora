"""BERT with one extra layer on top that decides between two answers, and four ways to train it."""
import torch
from torch import nn
from transformers import AutoModel

from .lora import add_lora


class Judge(nn.Module):
    def __init__(self, body, size, classes=2):
        super().__init__()
        self.body, self.drop, self.decide = body, nn.Dropout(0.1), nn.Linear(size, classes)

    def forward(self, ids, real):
        return self.decide(self.drop(self.body(input_ids=ids, attention_mask=real).last_hidden_state[:, 0]))


def build(method, name="bert-base-uncased", r=8, body=None):
    """method: "frozen" (only the new layer learns), "bias" (also the bias numbers), "lora", or "full" (everything learns)."""
    body = body or AutoModel.from_pretrained(name)
    if method == "lora":
        add_lora(body, r=r)
    elif method in ("frozen", "bias"):
        for n, p in body.named_parameters():
            p.requires_grad_(method == "bias" and n.endswith("bias"))
    elif method != "full":
        raise ValueError(method)
    return Judge(body, body.config.hidden_size)
