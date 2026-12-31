"""LoRA (low-rank adaptation): leave the big model alone, and learn a small correction beside it.

A layer in BERT multiplies by a table W with 768 x 768 = 589,824 numbers. LoRA freezes W and adds two thin tables:

    output = x W  +  x A B x scale        A is 768 x r, B is r x 768

With r = 8 that is 12,288 numbers to learn, about 2% of W. B starts at zero, so at first nothing changes.

The LoRA paper writes the scale as alpha / r and keeps alpha the same. Then a smaller r means larger steps: with
alpha = 16 and r = 1, training fell apart. Here the scale is always 2, so changing r does not also change the step size.
"""
import math

import torch
from torch import nn


class LoRA(nn.Module):
    def __init__(self, layer, r=8, scale=2.0, drop=0.1):
        super().__init__()
        self.layer, self.r, self.scale, self.drop, self.merged = layer, r, scale, nn.Dropout(drop), False
        for p in layer.parameters():
            p.requires_grad_(False)
        n_in, n_out = layer.in_features, layer.out_features
        self.A = nn.Parameter(torch.empty(n_in, r, device=layer.weight.device).normal_(0, 1 / math.sqrt(r)))
        self.B = nn.Parameter(torch.zeros(r, n_out, device=layer.weight.device))

    def change(self):
        """The full-size correction, in the shape that PyTorch stores a layer's weights."""
        return (self.A @ self.B).T * self.scale

    def forward(self, x):
        out = self.layer(x)
        return out if self.merged else out + self.drop(x) @ self.A @ self.B * self.scale

    @torch.no_grad()
    def merge(self):
        """Add the correction into the big table. The model is then exactly as fast as before, with nothing extra to run."""
        if not self.merged:
            self.layer.weight += self.change()
            self.merged = True

    @torch.no_grad()
    def unmerge(self):
        if self.merged:
            self.layer.weight -= self.change()
            self.merged = False


def add_lora(model, names=("query", "value"), **options):
    """Freeze the model, then wrap every layer whose name ends in one of `names`. Returns the wrapped layers."""
    for p in model.parameters():
        p.requires_grad_(False)
    found = []
    for path, module in list(model.named_modules()):
        for name, child in list(module.named_children()):
            if name in names and isinstance(child, nn.Linear):
                wrapped = LoRA(child, **options)
                setattr(module, name, wrapped)
                found.append(wrapped)
    if not found:
        raise ValueError(f"no linear layers named {names}")
    return found


def learnable(model):
    return {n: p for n, p in model.named_parameters() if p.requires_grad}


def save_small(model, path):
    """Save only what was learned. The big model never changed, so it does not need saving again."""
    torch.save({n: p.detach().cpu().clone() for n, p in learnable(model).items()}, path)
