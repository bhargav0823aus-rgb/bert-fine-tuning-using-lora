"""Draw what LoRA adds, and how much it learns for how little."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, GREEN, PURPLE, GREY = "#2563a8", "#c2571a", "#2e7d4f", "#7b4aa3", "#8a8a8a"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "figure.dpi": 150})


def picture(path):
    fig, ax = plt.subplots(figsize=(10, 3.4))
    box = lambda x, y, w, h, colour, text, inside="white": (ax.add_patch(plt.Rectangle((x, y), w, h, color=colour, lw=0)), ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=inside, fontsize=10))
    box(0, 0, 3, 3, "#c9ced6", "W\n768 × 768\n589,824 numbers\n\nfrozen", "#333333")
    ax.text(3.45, 1.5, "+", fontsize=26, ha="center", va="center")
    box(3.9, 0, 0.16, 3, GREEN, "")
    ax.text(3.98, 3.12, "A", ha="center", color=GREEN, fontsize=12)
    ax.text(4.2, -0.32, "768 × 8", ha="center", color=GREEN, fontsize=9)
    ax.text(4.45, 1.5, "×", fontsize=18, ha="center", va="center")
    box(4.8, 1.42, 3, 0.16, GREEN, "")
    ax.text(6.3, 1.68, "B", ha="center", color=GREEN, fontsize=12)
    ax.text(6.3, 1.08, "8 × 768", ha="center", color=GREEN, fontsize=9)
    ax.text(8.1, 1.9, "Only these two learn:\n12,288 numbers,\nabout 2% of W", color=GREEN, fontsize=11, va="center")
    ax.text(8.1, 0.75, "B starts at zero, so at first\nnothing changes", color="#555555", fontsize=9.5, va="center")
    ax.set(xlim=(-0.1, 10.9), ylim=(-0.55, 3.4), aspect="equal")
    ax.axis("off")
    fig.savefig(path, bbox_inches="tight")


def main():
    picture("images/lora.png")
    m = json.loads(Path("results/metrics.json").read_text())
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4), width_ratios=[1.35, 1])
    names = {"frozen": ("new layer only", GREY), "bias": ("bias numbers", PURPLE), "full": ("everything", ORANGE)}
    lora = [(v["numbers_learned"], 100 * v["accuracy"], k) for k, v in m["runs"].items() if k.startswith("lora")]
    a.plot(*zip(*[(x, y) for x, y, _ in lora]), color=BLUE, lw=1.5, zorder=1)
    for k, v in m["runs"].items():
        colour, x, y = names.get(k, ("", BLUE))[1], v["numbers_learned"], 100 * v["accuracy"]
        low, high = (100 * u for u in v["interval"])
        a.errorbar(x, y, [[y - low], [high - y]], color=colour, fmt="o", ms=6, elinewidth=1.2, ecolor=colour, alpha=0.9, zorder=2)
        if k.startswith("lora"):
            a.text(x, high + 0.2, k.replace("lora ", ""), ha="center", fontsize=8.5, color=BLUE)
    for k, x, y, side in (("frozen", 2.2e3, 85.2, "left"), ("bias", 1.05e5, 87.1, "center"), ("full", 7e7, 92.4, "right")):
        a.text(x, y, f"{names[k][0]}\n{100 * m['runs'][k]['accuracy']:.1f}%", color=names[k][1], fontsize=9.5, ha=side)
    a.text(1.4e4, 90.2, "LoRA", color=BLUE, fontsize=11.5)
    a.set_xscale("log")
    a.set(xlabel="How many numbers were trained (log scale)", ylabel="Accuracy on new reviews (%)", title="Most of the gain, with a fraction of the numbers", xlim=(8e2, 3e8), ylim=(82.5, 95))
    share = m["full_training_change"]
    b.plot(range(len(share)), [100 * v for v in share.values()], marker="o", color=ORANGE, lw=2)
    b.set_xticks(range(len(share)), list(share))
    b.set(xlabel="Rank (number of directions kept)", ylabel="Share of the change captured (%)", title="How simple is the change made by full training?", ylim=(0, 100))
    fig.tight_layout()
    fig.savefig("results/scores.png")


if __name__ == "__main__":
    main()
