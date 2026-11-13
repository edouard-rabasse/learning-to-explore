"""Grid search of the baseline hyperparameters on validation tasks.

    uv run python scripts/grid_search.py --horizons 20 50 100 --episodes 10000 --out grid_search.csv

Prints a ranking per horizon and, with `--out`, writes one CSV row per (horizon, agent, config)
with the mean regret and its 95% CI, so tables and figures can be made without rerunning.
The Bayes-optimal agent is included as a reference row (the best any agent can do).

Tunes on `--task-seed` (1 by default), which must differ from the `task_seed` the results are
reported on (0), otherwise picking the best of many configs biases the baselines' score down.
Every config plays the same tasks with a freshly seeded simulator (common random numbers),
and regret is paired with the oracle, so differences between configs are not simulator noise.
The simulator and the agents get independent seeds derived from `--seed` (see `derive_seeds`),
so the payouts are not correlated with the agents' random choices.
"""

import argparse
import csv
import itertools
from pathlib import Path

import numpy as np

from l2e.agents import BanditOracleAgent, EpsilonGreedyAgent, UCB1Agent
from l2e.bandit import BernoulliBandit
from l2e.dp import BayesOptimalBanditAgent
from l2e.evaluate import derive_seeds, evaluate

GRIDS = {
    # Finer and wider grid for H = 100. At H <= 50 the best eps and c grew with the horizon
    # (best eps = 0.2 and best c = 0.25 at H = 50, eps = 0.2 on the edge), so both ranges are
    # extended upwards. eps = 0 (pure greedy) and decay = 1 (constant eps) are the two limits.
    "epsilon_greedy": (
        EpsilonGreedyAgent,
        {
            "epsilon": np.round(np.linspace(0.0, 0.3, 13), 3).tolist(),  # step 0.025
            "decay": [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0],
        },
    ),
    # Step 0.025 up to 0.6 around the previous optimum, plus two coarse points to show the rise.
    "ucb1": (UCB1Agent, {"c": np.round(np.linspace(0.0, 0.6, 25), 3).tolist() + [0.75, 1.0]}),
}


def mean_ci(regret: np.ndarray) -> tuple[float, float]:
    """Mean and 95% CI half-width of per-episode regrets."""
    return float(regret.mean()), float(1.96 * regret.std() / np.sqrt(len(regret)))


def write_csv(rows: list[dict], path: Path) -> None:
    """One row per (horizon, agent, config); hyperparameters an agent doesn't have are left empty."""
    params = sorted({k for grid in (g for _, g in GRIDS.values()) for k in grid})
    fields = ["horizon", "agent", *params, "regret_mean", "regret_ci", "episodes", "task_seed", "seed"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--horizons", type=int, nargs="+", default=[20, 50, 100])
    parser.add_argument("--episodes", type=int, default=10000)
    parser.add_argument("--task-seed", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, help="CSV file to write the results to (optional)")
    args = parser.parse_args()

    env_seed, agent_seed = derive_seeds(args.seed)
    meta = {"episodes": args.episodes, "task_seed": args.task_seed, "seed": args.seed}
    rows = []

    for horizon in args.horizons:
        rng = np.random.default_rng(args.task_seed)
        states = [BernoulliBandit(horizon=horizon).sample_initial_state(rng) for _ in range(args.episodes)]

        def total_reward(agent):
            return evaluate(agent, BernoulliBandit(horizon=horizon, seed=env_seed), states).sum(axis=1)

        best = total_reward(BanditOracleAgent())

        print(f"\nH={horizon}")
        mean, ci = mean_ci(best - total_reward(BayesOptimalBanditAgent()))
        print(f"  {'bayes_optimal':15s} {'(reference)':28s} regret {mean:.2f} ± {ci:.2f}")
        rows.append({"horizon": horizon, "agent": "bayes_optimal", "regret_mean": mean, "regret_ci": ci, **meta})

        for name, (cls, grid) in GRIDS.items():
            scores = {}
            for values in itertools.product(*grid.values()):
                params = dict(zip(grid, values))
                kwargs = {**params, "seed": agent_seed} if "seed" in cls.__init__.__code__.co_varnames else params
                mean, ci = mean_ci(best - total_reward(cls(**kwargs)))
                key = ", ".join(f"{k}={v}" for k, v in params.items())
                scores[key] = (mean, ci)
                rows.append({"horizon": horizon, "agent": name, **params, "regret_mean": mean, "regret_ci": ci, **meta})
            for key, (mean, ci) in sorted(scores.items(), key=lambda kv: kv[1][0]):
                print(f"  {name:15s} {key:28s} regret {mean:.2f} ± {ci:.2f}")

    if args.out:
        write_csv(rows, args.out)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
