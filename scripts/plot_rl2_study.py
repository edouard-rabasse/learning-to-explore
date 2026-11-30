"""Figures of an RL2 study: runs.csv and references.csv from rl2_study.py, and every train_log.csv.

    uv run python scripts/plot_rl2_study.py multirun/2026-11-22_rl2_h20

Writes to <root>/figures/ (.pdf and .png):
- rl2_learning: validation regret of the longest runs during training, against the number of
  training games, one line per batch size (mean, min-max over seeds).
- rl2_budget: test regret of every (batch size, updates) config against its number of training
  games: along a line, 3k, 6k and 12k updates from left to right. Error bars: sd over seeds.
The cost is in games, not in time: the training time of a run depends on what else the machine runs.
- rl2_ablation: learning curves with and without the expected reward theta[a] in the loss.
Batch size is ordered, so it is one hue (RL2's red) from light to dark.
Bayes-optimal and tuned UCB1 are dashed, in their colors of the other figures. Tuned UCB1 is optimistic
on the validation tasks, where its c was picked.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, NullLocator

from l2e.report import AGENTS, STYLE, save

BATCH_COLORS = ["#f08e8d", "#e34948", "#a52a29"]  # light to dark, validated as an ordinal ramp
NO_EXPECTED = "#898781"
REFERENCES = {"bayes_optimal": "Bayes-optimal", "ucb1": "UCB1 (tuned)"}


def read_csv(path: Path) -> list[dict]:
    with path.open() as f:
        return [{k: parse(v) for k, v in row.items()} for row in csv.DictReader(f)]


def parse(v: str):
    if v in ("True", "False"):
        return v == "True"
    try:
        return int(v) if v.lstrip("-").isdigit() else float(v)
    except ValueError:
        return v


def curves(root: Path, runs: list[dict]) -> dict:
    """{(batch_size, updates, expected_reward): stacked train_log columns, shape (n_seeds, n_validations)}."""
    logs = defaultdict(list)
    for r in runs:
        logs[r["batch_size"], r["updates"], r["expected_reward"]].append(read_csv(root / r["run"] / "train_log.csv"))
    return {key: {k: np.array([[row[k] for row in log] for log in group]) for k in group[0][0]}
            for key, group in logs.items()}


def reference_lines(ax, refs, split):
    """Dashed levels of the references. No CI band: their CI is the noise of the tasks, which every
    agent shares, so it would hide differences that the paired gaps resolve."""
    for name, text in REFERENCES.items():
        ax.axhline(refs[name, split]["regret"], color=AGENTS[name][1], linestyle="--", linewidth=0.9, label=text)


def bayes_window(refs, top):
    """y-limits from just below Bayes-optimal (validation) to `top` times it: the end of training."""
    bayes = refs["bayes_optimal", "val"]["regret"]
    return 0.95 * bayes, top * bayes


def log_axis(ax, ticks):
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))


def legend(ax):
    """The RL2 runs first, then the references."""
    entries = sorted(zip(*ax.get_legend_handles_labels()), key=lambda e: e[1] in REFERENCES.values())
    ax.legend(*zip(*entries), loc="upper right")


def plot_learning(data, refs, batches, updates, width) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(width, 2.3))
    for b, color in zip(batches, BATCH_COLORS):
        c = data[b, updates, True]
        x, y = c["games"][0, 1:] / 1e6, c["val_greedy"][:, 1:]
        ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=0.18, linewidth=0)
        ax.plot(x, y.mean(0), color=color, linewidth=1.1, label=f"batch {b}")
    reference_lines(ax, refs, "val")
    log_axis(ax, [0.3, 1, 3, 10, 30, 100])
    ax.set_xlabel("Training games (millions)")
    ax.set_ylabel("Validation regret (greedy)")
    ax.set_ylim(*bayes_window(refs, 1.6))
    legend(ax)
    return fig


def plot_budget(runs, refs, batches, width) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(width, 2.3))
    for b, color in zip(batches, BATCH_COLORS):
        rows = [r for r in runs if r["batch_size"] == b and r["expected_reward"]]
        group = [[r for r in rows if r["updates"] == u] for u in sorted({r["updates"] for r in rows})]
        x = np.array([g[0]["games"] for g in group]) / 1e6
        y = np.array([np.mean([r["test_greedy"] for r in g]) for g in group])
        sd = np.array([np.std([r["test_greedy"] for r in g], ddof=1) for g in group])
        ax.errorbar(x, y, yerr=sd, color=color, marker="o", markersize=4, label=f"batch {b}")
    reference_lines(ax, refs, "test")
    log_axis(ax, [3, 10, 30, 100])
    ax.set_xlabel("Training games (millions)")
    ax.set_ylabel("Test regret (greedy)")
    lo, hi = ax.get_ylim()
    ax.set_ylim(min(lo, refs["bayes_optimal", "test"]["regret"] - 0.1 * (hi - lo)), hi + 0.35 * (hi - lo))
    legend(ax)
    return fig


def plot_ablation(data, refs, batch, updates, width) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(width, 2.3))
    for expected, color, label in ((True, BATCH_COLORS[1], r"reward $\theta_a$ (expected)"),
                                   (False, NO_EXPECTED, "reward = payout (sampled)")):
        c = data[batch, updates, expected]
        x, y = c["games"][0, 1:] / 1e6, c["val_greedy"][:, 1:]
        ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=0.18, linewidth=0)
        ax.plot(x, y.mean(0), color=color, linewidth=1.1, label=label)
    reference_lines(ax, refs, "val")
    ax.set_xlabel("Training games (millions)")
    ax.set_ylabel("Validation regret (greedy)")
    ax.set_ylim(*bayes_window(refs, 1.5))
    ax.legend(loc="upper right", title=f"batch {batch}, {updates} updates", title_fontsize=7)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=Path, help="study directory, with runs.csv and references.csv")
    parser.add_argument("--width", type=float, default=2.7, help="figure width in inches (half of the NeurIPS 5.5)")
    args = parser.parse_args()

    runs = read_csv(args.root / "runs.csv")
    refs = {(r["agent"], r["split"]): r for r in read_csv(args.root / "references.csv")}
    data = curves(args.root, runs)
    batches = sorted({r["batch_size"] for r in runs if r["expected_reward"]})
    longest = max(r["updates"] for r in runs)
    out = args.root / "figures"
    out.mkdir(exist_ok=True)

    plt.style.use(STYLE)
    save(plot_learning(data, refs, batches, longest, args.width), out / "rl2_learning")
    save(plot_budget(runs, refs, batches, args.width), out / "rl2_budget")
    ablated = [r for r in runs if not r["expected_reward"]]
    if ablated:
        save(plot_ablation(data, refs, ablated[0]["batch_size"], ablated[0]["updates"], args.width), out / "rl2_ablation")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
