"""Grid search of the baseline hyperparameters on validation tasks.

    uv run python scripts/grid_search.py --horizons 10 20 50 --episodes 4000

Tunes on `--task-seed` (1 by default), which must differ from the `task_seed` the results are
reported on (0), otherwise picking the best of many configs biases the baselines' score down.
Every config plays the same tasks with a freshly seeded simulator (common random numbers),
and regret is paired with the oracle, so differences between configs are not simulator noise.
The simulator and the agents get independent seeds derived from `--seed` (see `derive_seeds`),
so the payouts are not correlated with the agents' random choices.
"""

import argparse
import itertools

import numpy as np

from l2e.agents import BanditOracleAgent, EpsilonGreedyAgent, UCB1Agent
from l2e.bandit import BernoulliBandit
from l2e.evaluate import derive_seeds, evaluate

GRIDS = {
    "epsilon_greedy": (EpsilonGreedyAgent, {"epsilon": [0.0, 0.05, 0.1, 0.2, 0.3, 0.5], "decay": [0.7, 0.85, 1.0]}),
    "ucb1": (UCB1Agent, {"c": [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]}),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--horizons", type=int, nargs="+", default=[10, 20, 50])
    parser.add_argument("--episodes", type=int, default=4000)
    parser.add_argument("--task-seed", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    env_seed, agent_seed = derive_seeds(args.seed)

    for horizon in args.horizons:
        rng = np.random.default_rng(args.task_seed)
        states = [BernoulliBandit(horizon=horizon).sample_initial_state(rng) for _ in range(args.episodes)]

        def total_reward(agent):
            return evaluate(agent, BernoulliBandit(horizon=horizon, seed=env_seed), states).sum(axis=1)

        best = total_reward(BanditOracleAgent())

        print(f"\nH={horizon}")
        for name, (cls, grid) in GRIDS.items():
            scores = {}
            for values in itertools.product(*grid.values()):
                params = dict(zip(grid, values))
                if "seed" in cls.__init__.__code__.co_varnames:
                    params["seed"] = agent_seed
                regret = best - total_reward(cls(**params))
                key = ", ".join(f"{k}={v}" for k, v in zip(grid, values))
                scores[key] = (regret.mean(), 1.96 * regret.std() / np.sqrt(len(regret)))
            for key, (mean, ci) in sorted(scores.items(), key=lambda kv: kv[1][0]):
                print(f"  {name:15s} {key:28s} regret {mean:.2f} ± {ci:.2f}")


if __name__ == "__main__":
    main()
