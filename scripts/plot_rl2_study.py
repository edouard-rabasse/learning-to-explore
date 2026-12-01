"""Figures of an RL2 study: runs.csv and references.csv from rl2_study.py, and every train_log.csv.

    uv run python scripts/plot_rl2_study.py multirun/2026-11-22_rl2_h20

Writes to <root>/figures/ (.pdf and .png):
- rl2_learning: validation regret of the longest runs during training, against the number of
  training games, one line per batch size (mean, min-max over seeds). With one batch size, one line
  per seed instead, on a log scale, with the kept checkpoint of each seed starred.
- rl2_budget: regret above Bayes-optimal on the test tasks (exact gap, rl2_study.py) of every
  (batch size, updates) config against its number of training games: along a line, more updates
  from left to right. Error bars: sd over seeds.
The cost is in games, not in time: the training time of a run depends on what else the machine runs.
- rl2_ablation: learning curves with and without the expected reward theta[a] in the loss, at the
  ablated config with the most training games.
The main runs are those with the most common expected_reward; the others are the ablation.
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

BATCH_COLORS = {1024: "#f08e8d", 4096: "#e34948", 8192: "#a52a29"}  # light to dark, validated as an ordinal ramp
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


def log_axis(ax, lo, hi, values=()):
    """Log x-axis, ticked at the data when there are few values, else at 1, 3, 10, ..."""
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(NullLocator())
    values = sorted(set(values))
    ax.set_xticks(values if 0 < len(values) <= 4 else
                  [t for t in (0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000) if lo / 1.5 <= t <= hi * 1.5])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.3g}"))


def legend(ax, above=False):
    """The RL2 runs first, then the references. above: over the axes, when the curves fill them."""
    entries = sorted(zip(*ax.get_legend_handles_labels()), key=lambda e: e[1] in REFERENCES.values())
    if above:
        ax.legend(*zip(*entries), loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False,
                  fontsize=6, handlelength=1.5, columnspacing=1)
    else:
        ax.legend(*zip(*entries), loc="upper right")


def plot_learning(data, refs, batches, updates, main, width) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(width, 2.3))
    for b in batches:
        color = BATCH_COLORS[b]
        c = data[b, updates, main]
        x, y = c["games"][0, 1:] / 1e6, c["val_greedy"][:, 1:]
        ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=0.18, linewidth=0)
        ax.plot(x, y.mean(0), color=color, linewidth=1.1, label=f"batch {b}")
    reference_lines(ax, refs, "val")
    log_axis(ax, x[0], x[-1])
    ax.set_xlabel("Training games (millions)")
    ax.set_ylabel("Validation regret (greedy)")
    ax.set_ylim(*bayes_window(refs, 1.6))
    legend(ax)
    return fig


def plot_seeds(data, refs, batch, updates, main, width) -> plt.Figure:
    """One line per seed, for a study with one batch size: a mean hides how unstable a run is.
    Log y, so that no validation is clipped; linear x, as validations are evenly spaced in games.
    Star: the checkpoint kept, the best validation of the seed."""
    fig, ax = plt.subplots(figsize=(width, 2.3))
    color = BATCH_COLORS[batch]
    c = data[batch, updates, main]
    x, y = c["games"][0, 1:] / 1e6, c["val_greedy"][:, 1:]
    for i, seed in enumerate(y):
        first = i == 0
        ax.plot(x, seed, color=color, linewidth=0.5, alpha=0.6, label=f"batch {batch}, {len(y)} seeds" if first else None)
        k = seed.argmin()
        ax.plot(x[k], seed[k], marker="*", markersize=8, color=color, markeredgecolor="white", markeredgewidth=0.5,
                linestyle="none", zorder=5, label="kept checkpoint" if first else None)
    reference_lines(ax, refs, "val")
    ax.set_yscale("log")
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticks([t for t in (2, 3, 5, 10, 20) if t <= y.max()])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_ylim(0.95 * refs["bayes_optimal", "val"]["regret"], 1.1 * y.max())
    ax.set_xlim(0, x[-1])
    ax.set_xlabel("Training games (millions)")
    ax.set_ylabel("Validation regret (greedy)")
    legend(ax, above=True)
    return fig


def plot_budget(runs, refs, batches, main, width) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(width, 2.3))
    for b in batches:
        color = BATCH_COLORS[b]
        rows = [r for r in runs if r["batch_size"] == b and r["expected_reward"] == main]
        group = [[r for r in rows if r["updates"] == u] for u in sorted({r["updates"] for r in rows})]
        x = np.array([g[0]["games"] for g in group]) / 1e6
        y = np.array([np.mean([r["gap_exact"] for r in g]) for g in group])
        sd = np.array([np.std([r["gap_exact"] for r in g], ddof=1) for g in group])
        ax.errorbar(x, y, yerr=sd, color=color, marker="o", markersize=4, label=f"batch {b}")
    for name, text in REFERENCES.items():
        ax.axhline(refs[name, "test"]["gap_exact"], color=AGENTS[name][1], linestyle="--", linewidth=0.9, label=text)
    games = [r["games"] / 1e6 for r in runs]
    log_axis(ax, min(games), max(games), games)
    ax.set_xlabel("Training games (millions)")
    ax.set_ylabel("Regret above Bayes-optimal")
    lo, hi = ax.get_ylim()
    ax.set_ylim(min(lo, -0.1 * (hi - lo)), hi + 0.35 * (hi - lo))
    legend(ax)
    return fig


def plot_ablation(data, refs, batch, updates, width) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(width, 2.3))
    for expected, color, label in ((True, BATCH_COLORS[batch], r"reward $\theta_a$ (expected)"),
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
    main = max({r["expected_reward"] for r in runs}, key=lambda e: sum(r["expected_reward"] == e for r in runs))
    main_runs = [r for r in runs if r["expected_reward"] == main]
    batches = sorted({r["batch_size"] for r in main_runs})
    longest = max(r["updates"] for r in main_runs)
    out = args.root / "figures"
    out.mkdir(exist_ok=True)

    plt.style.use(STYLE)
    learning = (plot_seeds(data, refs, batches[0], longest, main, args.width) if len(batches) == 1 else
                plot_learning(data, refs, batches, longest, main, args.width))
    save(learning, out / "rl2_learning")
    save(plot_budget(runs, refs, batches, main, args.width), out / "rl2_budget")
    ablated = [r for r in runs if r["expected_reward"] != main]
    if ablated:
        r = max(ablated, key=lambda r: r["games"])
        save(plot_ablation(data, refs, r["batch_size"], r["updates"], args.width), out / "rl2_ablation")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
