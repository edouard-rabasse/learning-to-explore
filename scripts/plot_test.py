"""Cumulative regret of the tuned baselines, one panel per horizon, from one run directory per horizon.

    python scripts/plot_test.py multirun/test/H20 multirun/test/H50 multirun/test/H100 --out figures/

Each directory holds the runs of one horizon, with UCB1 and epsilon-greedy at the hyperparameters
tuned for that horizon. `l2e-report` on all of them at once would name the agents after their
hyperparameters (`ucb1 (c=0.2)`, `ucb1 (c=0.25)`, ...), so each would be a different agent with a
different color. Here the hyperparameters are dropped from the names, so an agent keeps its
color across horizons, and the panels are drawn by `report.plot_curves`.
"""

import argparse
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt

from l2e.report import STYLE, aggregate, load_runs, plot_curves, save


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("roots", type=Path, nargs="+", help="one run directory per horizon")
    parser.add_argument("--out", type=Path, default=Path("."), help="directory for the figure")
    parser.add_argument("--reference", default="oracle", help="agent that regret is measured against")
    parser.add_argument("--hide", nargs="*", default=["random", "fixed"], help="agents left out")
    parser.add_argument("--width", type=float, default=5.5, help="figure width in inches (NeurIPS text width: 5.5)")
    args = parser.parse_args()

    runs = []
    for root in args.roots:
        for run in load_runs(root):
            horizon = run.rewards.shape[1]
            runs.append(replace(run, agent=run.agent.split(" ")[0], setting=(("env.horizon", str(horizon)),)))

    plt.style.use(STYLE)
    args.out.mkdir(parents=True, exist_ok=True)
    save(plot_curves(aggregate(runs, args.reference), args.reference, args.hide, args.width), args.out / "cumulative")
    print(f"wrote {args.out}/cumulative (.pdf, .png)")


if __name__ == "__main__":
    main()
