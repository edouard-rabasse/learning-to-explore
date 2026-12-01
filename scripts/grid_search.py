"""Grid search of the baseline hyperparameters on validation tasks.

    uv run python scripts/grid_search.py --horizons 20 50 100 --episodes 10000 --out grid_search.csv
    uv run python scripts/grid_search.py --arms 3 --horizons 20 50 --max-epsilon 1 --out grid_search_k3.csv

Prints a ranking per horizon and, with `--out`, writes one CSV row per (horizon, agent, config)
with the mean regret and its 95% CI, so tables and figures can be made without rerunning.
The Bayes-optimal agent is included as a reference row (the best any agent can do), when its
belief MDP is small enough to solve.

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
from l2e.dp import BayesOptimalBanditAgent, n_belief_states
from l2e.evaluate import derive_seeds, evaluate

GRIDS = {
    # The best eps grows with the horizon: at H = 100 it was on the edge of [0, 0.3], so the
    # range goes up to 0.5. eps = 0 (pure greedy) and decay = 1 (constant eps) are the two limits.
    "epsilon_greedy": (
        EpsilonGreedyAgent,
        {
            "epsilon": np.round(np.linspace(0.0, 0.5, 21), 3).tolist(),  # step 0.025
            "decay": [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0],
        },
    ),
    # Step 0.025 up to 0.6 around the previous optimum, plus two coarse points to show the rise.
    "ucb1": (UCB1Agent, {"c": np.round(np.linspace(0.0, 0.6, 25), 3).tolist() + [0.75, 1.0]}),
}


MAX_DP_STATES = 5_000_000  # 4.6M at 2 arms and H = 100: 12 s and a few GB


def mean_ci(regret: np.ndarray) -> tuple[float, float]:
    """Mean and 95% CI half-width of per-episode regrets."""
    return float(regret.mean()), float(1.96 * regret.std() / np.sqrt(len(regret)))


def write_csv(rows: list[dict], path: Path) -> None:
    """One row per (horizon, agent, config); hyperparameters an agent doesn't have are left empty."""
    params = sorted({k for grid in (g for _, g in GRIDS.values()) for k in grid})
    fields = ["arms", "horizon", "agent", *params, "regret_mean", "regret_ci", "episodes", "task_seed", "seed"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def best_configs(*paths: Path) -> dict[tuple[int, int, str], dict]:
    """{(arms, horizon, agent): hyperparameters with the lowest validation regret} from CSVs of --out."""
    best = {}
    for path in paths:
        with path.open() as f:
            for row in csv.DictReader(f):
                if row["agent"] not in GRIDS:
                    continue
                key = (int(row["arms"]), int(row["horizon"]), row["agent"])
                if key not in best or float(row["regret_mean"]) < best[key][0]:
                    best[key] = (float(row["regret_mean"]), {k: float(row[k]) for k in GRIDS[row["agent"]][1]})
    return {key: params for key, (_, params) in best.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--horizons", type=int, nargs="+", default=[20, 50, 100])
    parser.add_argument("--arms", type=int, default=2, help="number of arms, all with a Beta(1, 1) prior")
    parser.add_argument("--max-epsilon", type=float, default=0.5, help="epsilon grid: 0 to this, step 0.025")
    parser.add_argument("--episodes", type=int, default=10000)
    parser.add_argument("--task-seed", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, help="CSV file to write the results to (optional)")
    args = parser.parse_args()

    env_seed, agent_seed = derive_seeds(args.seed)
    GRIDS["epsilon_greedy"][1]["epsilon"] = np.round(np.arange(0, args.max_epsilon + 1e-9, 0.025), 3).tolist()
    meta = {"arms": args.arms, "episodes": args.episodes, "task_seed": args.task_seed, "seed": args.seed}
    prior = {"alphas": [1.0] * args.arms, "betas": [1.0] * args.arms}
    rows = []

    for horizon in args.horizons:
        rng = np.random.default_rng(args.task_seed)
        states = [BernoulliBandit(**prior, horizon=horizon).sample_initial_state(rng) for _ in range(args.episodes)]

        def total_reward(agent):
            return evaluate(agent, BernoulliBandit(**prior, horizon=horizon, seed=env_seed), states).sum(axis=1)

        best = total_reward(BanditOracleAgent())

        print(f"\nH={horizon}, {args.arms} arms")
        if n_belief_states(args.arms, horizon) <= MAX_DP_STATES:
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
