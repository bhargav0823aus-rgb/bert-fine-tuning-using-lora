"""Train BERT on film reviews in several ways, and compare how much each one learns with how much it costs."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from .groups import group_by_sentence
from .lora import learnable, save_small
from .model import build

DATA = Path(os.environ.get("DATA_DIR", "data"))
RATES = {"frozen": 1e-3, "bias": 1e-3, "lora": 5e-4, "full": 3e-5}  # small sets of numbers can take larger steps


def load(split):
    t = pd.read_parquet(DATA / f"sst2_{split}.parquet")
    return t["sentence"].str.strip().tolist(), t["label"].to_numpy()


def pad(rows, device):
    width = max(map(len, rows))
    ids = torch.tensor([r + [0] * (width - len(r)) for r in rows], device=device)
    return ids, (ids != 0).long()


@torch.no_grad()
def right(model, rows, y, device):
    model.eval()
    order, out = sorted(range(len(rows)), key=lambda i: len(rows[i])), np.zeros(len(rows), bool)
    for i in range(0, len(rows), 256):
        pick = order[i:i + 256]
        with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
            out[pick] = model(*pad([rows[j] for j in pick], device)).argmax(1).cpu().numpy() == y[pick]
    model.train()
    return out


def train(model, rows, y, rate, rounds, device, size=64, seed=0, log=lambda text: None):
    rng, params = np.random.default_rng(seed), list(learnable(model).values())
    step, total, t, start = torch.optim.AdamW(params, rate, weight_decay=0.01), rounds * (len(rows) // size), 0, time.time()
    model.train()
    for r in range(rounds):
        order = rng.permutation(len(rows))
        chunks = [order[i:i + size * 32] for i in range(0, len(order), size * 32)]  # sort by length inside large chunks, to waste less on filler
        groups = [c[np.argsort([len(rows[j]) for j in c])][i:i + size] for c in chunks for i in range(0, len(c), size)]
        rng.shuffle(groups := [g for g in groups if len(g) == size])
        for pick in groups:
            t += 1
            for g in step.param_groups:
                g["lr"] = rate * min(t / (0.06 * total), max(0.0, (total - t) / (0.94 * total)) + 1e-3)
            with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
                loss = torch.nn.functional.cross_entropy(model(*pad([rows[j] for j in pick], device)).float(), torch.tensor(y[pick], device=device))
            step.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            step.step()
        log(f"round {r + 1}, loss {loss.item():.3f}, {time.time() - start:.0f}s")
    return time.time() - start


def share_in_few_directions(before, after, ranks=(1, 2, 4, 8, 16, 32, 64)):
    """How simple was the change that full training made to one table? 1.0 at rank 8 would mean that rank 8 captures all of it."""
    s = torch.linalg.svdvals((after - before).float()) ** 2
    return {r: round((s[:r].sum() / s.sum()).item(), 4) for r in ranks}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rounds", type=int, default=2)
    a = p.parse_args()
    device, tok = "cuda" if torch.cuda.is_available() else "cpu", AutoTokenizer.from_pretrained("bert-base-uncased")
    (texts, y), (test_texts, test_y) = load("train"), load("validation")
    rows, test = ([tok(t).input_ids for t in part] for part in (texts, test_texts))
    group, rng = np.array(group_by_sentence(texts)), np.random.default_rng(0)
    held = np.isin(group, rng.permutation(group.max() + 1)[:350])  # whole sentences, so no snippet leaks into the check
    kept, check = np.flatnonzero(~held), np.flatnonzero(held)
    report, path = {"train": len(kept), "check": len(check), "test": len(test), "rounds": a.rounds, "runs": {}}, Path("results/metrics.json")
    path.parent.mkdir(exist_ok=True), Path("artifacts").mkdir(exist_ok=True)
    for method, r in (("frozen", 0), ("bias", 0), ("lora", 1), ("lora", 2), ("lora", 4), ("lora", 8), ("lora", 16), ("lora", 32), ("full", 0)):
        torch.manual_seed(0)
        name, model = method + (f" r={r}" if r else ""), build(method, r=r or 8).to(device)
        before = {n: q.detach().cpu().clone() for n, q in model.named_parameters() if method == "full" and n.endswith(("query.weight", "value.weight"))}
        learn = learnable(model)
        torch.cuda.reset_peak_memory_stats() if device == "cuda" else None
        seconds = train(model, [rows[i] for i in kept], y[kept], RATES[method], a.rounds, device, log=lambda text: print(name, text, flush=True))
        memory = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0
        ok, small = right(model, test, test_y, device), Path(f"artifacts/{name.replace(' ', '_')}.pt")
        save_small(model, small)
        means = ok[rng.integers(0, len(ok), (2000, len(ok)))].mean(1)
        report["runs"][name] = {"numbers_learned": sum(q.numel() for q in learn.values()), "share": round(sum(q.numel() for q in learn.values()) / sum(q.numel() for q in model.parameters()), 5),
                                "accuracy": round(float(ok.mean()), 4), "interval": [round(float(v), 4) for v in np.percentile(means, (2.5, 97.5))],
                                "check": round(float(right(model, [rows[i] for i in check], y[check], device).mean()), 4), "seconds": round(seconds),
                                "file_mb": round(small.stat().st_size / 1e6, 2), "gpu_memory_gb": round(memory, 2)}
        if before:
            after = dict(model.named_parameters())
            tables = [share_in_few_directions(b.to(device), after[n].detach()) for n, b in before.items()]
            report["full_training_change"] = {r: round(float(np.mean([t[r] for t in tables])), 4) for r in tables[0]}
        path.write_text(json.dumps(report, indent=2))
        print(name, report["runs"][name], flush=True)
        del model
        torch.cuda.empty_cache() if device == "cuda" else None
    print(report["full_training_change"])


if __name__ == "__main__":
    main()
