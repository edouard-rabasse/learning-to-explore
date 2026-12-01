"""Main results: every agent at H = 20, 50 and 100 under one protocol, as a table and cumulative regret.

    uv run python scripts/eval_main_table.py --out final_submission/figures

Protocol (l2e.protocol): task_seed 0, seeds 0, 1, 2 replay the same --episodes tasks, so 30,000 games
per horizon by default, and every agent plays the same games. Intervals are over the tasks. The baselines use the hyperparameters
with the lowest validation regret in the grid search (task_seed 1). RL2 uses, at each horizon, the
config of its study with the lowest validation regret, the run of training seed i playing seed i.
Writes results.md, results.tex, cumulative.pdf/.png, and gaps.csv: the exact expected regret of
every agent above Bayes-optimal at each horizon (protocol.advantages), far more precise than the
difference of the regrets of the table.
"""

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from l2e.agents import (
    BanditOracleAgent,
    EpsilonGreedyAgent,
    FixedActionAgent,
    RandomAgent,
    ThompsonSamplingAgent,
    UCB1Agent,
)
from l2e.bandit import BernoulliBandit
from l2e.dp import BayesOptimalBanditAgent
from l2e.evaluate import derive_seeds, evaluate
from l2e.protocol import (
    BayesQ,
    advantages,
    best_runs,
    counts_before,
    mean_ci,
    play_recorded,
    rl2_games,
    seed_means,
    tasks,
)
from l2e.report import STYLE, Run, aggregate, latex_table, markdown_table, plot_curves, save

sys.path.insert(0, str(Path(__file__).parent))
from grid_search import best_configs

PRIOR = ([1.0, 1.0], [1.0, 1.0])
STUDIES = {20: Path("multirun/2026-11-22_rl2_h20"), 50: Path("multirun/2026-11-30_rl2_h50"),
           100: Path("multirun/2026-11-30_rl2_h100")}


def eval_horizon(horizon, seeds, episodes, tuned, rl2_runs) -> tuple[list[Run], dict]:
    bayes = BayesOptimalBanditAgent()  # solves once, at its first game
    agents = {
        "bayes_optimal": lambda s: bayes,
        "ucb1": lambda s: UCB1Agent(**tuned["ucb1"]),
        "epsilon_greedy": lambda s: EpsilonGreedyAgent(**tuned["epsilon_greedy"], seed=s),
        "thompson_sampling": lambda s: ThompsonSamplingAgent(seed=s),
        "random": lambda s: RandomAgent(seed=s),
        "fixed": lambda s: FixedActionAgent(action=0),
    }
    setting = (("env.horizon", str(horizon)),)
    runs, gaps = [], {}
    bayes_q = BayesQ(*PRIOR, horizon)
    for i, seed in enumerate(seeds):
        env_seed, agent_seed = derive_seeds(seed)
        theta = tasks(*PRIOR, horizon, episodes)
        oracle = evaluate(BanditOracleAgent(), BernoulliBandit(*PRIOR, horizon, seed=env_seed), theta)
        runs.append(Run("oracle", setting, (str(seed), "0"), oracle))
        played = {name: play_recorded(make(agent_seed), *PRIOR, horizon, theta, env_seed) for name, make in agents.items()}
        if rl2_runs:
            games = rl2_games(rl2_runs[i], theta, horizon, env_seed)
            played["rl2"] = games.actions, games.payouts
        for name, (actions, payouts) in played.items():
            runs.append(Run(name, setting, (str(seed), "0"), payouts.astype(float)))
            gap = advantages(bayes_q(counts_before(actions, payouts, 2)), actions).sum(1)
            gaps.setdefault(name, []).append(gap)
    return runs, {name: np.concatenate(g) for name, g in gaps.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--horizons", type=int, nargs="+", default=[20, 50, 100])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--episodes", type=int, default=10000, help="games per seed")
    parser.add_argument("--grid", type=Path, default=Path("multirun/grid_search/grid_search.csv"))
    parser.add_argument("--out", type=Path, default=Path("final_submission/figures"))
    parser.add_argument("--width", type=float, default=5.5)
    args = parser.parse_args()

    tuned = best_configs(args.grid)
    jobs = {}
    with ProcessPoolExecutor(len(args.horizons)) as pool:
        for h in args.horizons:
            params = {agent: tuned[2, h, agent] for agent in ("ucb1", "epsilon_greedy")}
            rl2 = best_runs(STUDIES[h]) if h in STUDIES else None
            print(f"H={h}: {params}, RL2 {[p.parent.name for p in rl2] if rl2 else None}")
            jobs[h] = pool.submit(eval_horizon, h, args.seeds, args.episodes, params, rl2)
        results = {h: job.result() for h, job in jobs.items()}

    args.out.mkdir(parents=True, exist_ok=True)
    table = aggregate([run for runs, _ in results.values() for run in runs], "oracle")
    md = markdown_table(table, "oracle")
    print(md)
    (args.out / "results.md").write_text(md + "\n")
    (args.out / "results.tex").write_text(latex_table(table, "oracle") + "\n")
    with (args.out / "gaps.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["horizon", "agent", "games", "gap_exact", "gap_exact_ci", "seed_gaps_exact"])
        n = len(args.seeds)
        for h, (_, gaps) in results.items():
            for name, gap in gaps.items():
                mean, ci = mean_ci(gap, n)
                writer.writerow([h, name, len(gap), mean, ci, seed_means(gap, n)])
                print(f"H={h} {name:18s} exact gap to Bayes-optimal {mean:+.4f} ± {ci:.4f} (seeds {seed_means(gap, n)})")

    plt.style.use(STYLE)
    save(plot_curves(table, "oracle", ["random", "fixed"], args.width), args.out / "cumulative")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
