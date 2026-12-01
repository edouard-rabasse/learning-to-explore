"""Figures of the grid search results written by `grid_search.py --out`.

    python scripts/plot_grid_search.py grid_search.csv --out figures/

Writes `grid_eps.pdf/.png`: one heatmap of the epsilon-greedy regret over (epsilon, decay) per
horizon, side by side, with a star on the best config. The color scale of each panel is capped at
its 80th percentile, so the worst configs (mostly constant epsilon, decay = 1) share the darkest
color.
Writes `grid_ucb1.pdf/.png`: the UCB1 regret against c, one line per horizon, with its best c
marked and its Bayes-optimal regret dashed, in the same color.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from l2e.report import STYLE, save


def load(path: Path) -> dict[int, dict[str, list[dict]]]:
    """Rows grouped by horizon, then by agent, with numbers parsed (empty cells dropped)."""
    data = defaultdict(lambda: defaultdict(list))
    with path.open() as f:
        for row in csv.DictReader(f):
            row = {k: (v if k == "agent" else float(v)) for k, v in row.items() if v != ""}
            data[int(row["horizon"])][row["agent"]].append(row)
    return data


def plot_eps(data, width) -> plt.Figure:
    horizons = sorted(data)
    fig, axes = plt.subplots(1, len(horizons), figsize=(width, 2.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, h in zip(axes, horizons):
        rows = data[h]["epsilon_greedy"]
        eps = sorted({r["epsilon"] for r in rows})
        decays = sorted({r["decay"] for r in rows})
        regret = np.full((len(decays), len(eps)), np.nan)
        for r in rows:
            regret[decays.index(r["decay"]), eps.index(r["epsilon"])] = r["regret_mean"]

        # Sequential single hue, darker = more regret. Capped at the 80th percentile, otherwise
        # constant eps (decay = 1) at large eps takes the whole scale and the rest looks flat
        vmax = np.nanpercentile(regret, 80)
        im = ax.imshow(regret, origin="lower", aspect="auto", cmap="Oranges", vmin=np.nanmin(regret), vmax=vmax)
        i, j = np.unravel_index(np.nanargmin(regret), regret.shape)
        ax.plot(j, i, marker="*", markersize=9, color="#0b0b0b", markeredgecolor="white", markeredgewidth=0.6)

        step = int(np.ceil(len(eps) / 6))  # about 6 labels: 0, 0.1, ..., 0.5 on the default grid
        ax.set_xticks(range(0, len(eps), step), [f"{e:g}" for e in eps[::step]])
        ax.set_yticks(range(len(decays)), [f"{d:g}" for d in decays])
        ax.tick_params(axis="y", labelsize=6)
        ax.grid(False)
        ax.set_xlabel(r"$\epsilon$")
        ax.set_title(f"$H={h}$\nbest: $\\epsilon$={eps[j]:g}, decay={decays[i]:g}", fontsize=7)
        cbar = fig.colorbar(im, ax=ax, location="bottom", pad=0.03, aspect=18, extend="max")
        cbar.set_label("Regret", fontsize=7)
        cbar.ax.tick_params(labelsize=6)
        cbar.outline.set_linewidth(0.4)
    axes[0].set_ylabel("decay")
    return fig


def plot_ucb1(data, width) -> plt.Figure:
    horizons = sorted(data)
    # Horizon is ordered, so one hue (UCB1's green) from light to dark rather than unrelated colors
    colors = plt.get_cmap("Greens")(np.linspace(0.5, 0.95, len(horizons)))
    fig, ax = plt.subplots(figsize=(width, 2.4))
    for h, color in zip(horizons, colors):
        rows = sorted(data[h]["ucb1"], key=lambda r: r["c"])
        c, mean, ci = (np.array([r[k] for r in rows]) for k in ("c", "regret_mean", "regret_ci"))
        ax.fill_between(c, mean - ci, mean + ci, color=color, alpha=0.2, linewidth=0)
        k = int(np.argmin(mean))
        ax.plot(c, mean, color=color, label=f"$H={h}$ (best $c$={c[k]:g})")
        ax.axhline(data[h]["bayes_optimal"][0]["regret_mean"], color=color, linestyle="--", linewidth=0.8)
        ax.plot(c[k], mean[k], marker="*", markersize=9, color=color, markeredgecolor="white", zorder=5)
    ax.plot([], [], color="#52514e", linestyle="--", linewidth=0.8, label="Bayes-optimal")
    ax.set_xlabel("$c$")
    ax.set_ylabel("Regret")
    ax.legend(loc="upper left")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv", type=Path, help="CSV written by grid_search.py --out")
    parser.add_argument("--out", type=Path, default=Path("."), help="directory for the figures")
    parser.add_argument("--width", type=float, default=5.5, help="epsilon-greedy figure width in inches (text width)")
    parser.add_argument("--ucb1-width", type=float, default=2.7, help="UCB1 figure width in inches (half of 5.5)")
    args = parser.parse_args()

    plt.style.use(STYLE)
    data = load(args.csv)
    args.out.mkdir(parents=True, exist_ok=True)
    save(plot_eps(data, args.width), args.out / "grid_eps")
    save(plot_ucb1(data, args.ucb1_width), args.out / "grid_ucb1")
    print(f"wrote {args.out}/grid_eps and grid_ucb1 (.pdf, .png)")


if __name__ == "__main__":
    main()
