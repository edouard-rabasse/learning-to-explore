"""Test every RL2 run of a study on the reported tasks, next to the reference agents.

    uv run python scripts/rl2_study.py multirun/2026-11-22_rl2_h20

Writes to the study directory:
- runs.csv: one row per run, with its config, training cost, validation regret (best checkpoint)
  and test regret of the greedy and the sampled policy, and its paired difference with Bayes-optimal
  (gap) and with tuned UCB1 (vs_ucb1). gap_exact is the expected gap of the greedy policy from the
  Bayes-optimal advantages of its actions (protocol.advantages): no payout noise, so about 10 times
  more precise than gap.
- references.csv: Bayes-optimal, tuned UCB1 and Thompson sampling on the test tasks (with their gap
  to Bayes-optimal), and their pseudo-regret on the validation tasks (the metric of train_log.csv).
  UCB1 is tuned on those validation tasks, so its validation regret is optimistic.
- summary.md (also printed): the configs ranked by test regret, mean ± sd over seeds.

Test protocol of the baselines table: task_seed 0, simulator and agents seeded from seed 0, regret
paired with the oracle on the same payouts. The gap to Bayes-optimal is paired game by game too,
so it is much more precise than the difference of two regrets.

train_seconds is what the run measured, which depends on what else the machine was running: compare
configs by their number of training games, and time a run alone for its cost.
"""

import argparse
import csv
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch

from l2e.agents import BanditOracleAgent, ThompsonSamplingAgent, UCB1Agent
from l2e.bandit import BernoulliBandit
from l2e.dp import BayesOptimalBanditAgent
from l2e.evaluate import derive_seeds
from l2e.protocol import BayesQ, advantages, counts_before, play_recorded, rl2_games
from l2e.rl2 import RL2Agent, load_model

PRIOR = ([1.0, 1.0], [1.0, 1.0])
UCB1_C = {20: 0.2, 50: 0.25, 100: 0.275}  # tuned by scripts/grid_search.py on task_seed 1
Z = 1.96


def tasks(horizon, task_seed, n):
    rng = np.random.default_rng(task_seed)
    return [BernoulliBandit(horizon=horizon).sample_initial_state(rng) for _ in range(n)]


def play_all(agent, horizon, states, env_seed) -> tuple[np.ndarray, np.ndarray]:
    """Total reward and pseudo-regret sum_t max(theta) - theta[a_t] of every game."""
    pomdp = BernoulliBandit(horizon=horizon, seed=env_seed)
    rewards, pseudo = np.zeros(len(states)), np.zeros(len(states))
    for i, s in enumerate(states):
        pomdp.reset(s)
        agent.reset(pomdp)
        done = False
        while not done:
            a = agent.act()
            pseudo[i] += s.max() - s[a]
            obs, reward, done = pomdp.step(a)
            agent.update(a, obs, reward)
            rewards[i] += reward
    return rewards, pseudo


def mean_ci(x) -> tuple[float, float]:
    return float(x.mean()), float(Z * x.std(ddof=1) / np.sqrt(len(x)))


def references(horizon, test_states, val_states, env_seed, agent_seed, bayes_q) -> tuple[dict, list[dict]]:
    """Per-game test regret of the oracle-paired references, and their rows for references.csv."""
    oracle = play_all(BanditOracleAgent(), horizon, test_states, env_seed)[0]
    agents = {
        "bayes_optimal": BayesOptimalBanditAgent,
        "ucb1": lambda: UCB1Agent(c=UCB1_C[horizon]),
        "thompson_sampling": lambda: ThompsonSamplingAgent(seed=agent_seed),
    }
    regrets, rows = {"oracle": oracle}, []
    for name, make in agents.items():
        actions, payouts = play_recorded(make(), *PRIOR, horizon, np.stack(test_states), env_seed)
        regrets[name] = oracle - payouts.sum(1)
        exact = mean_ci(advantages(bayes_q(counts_before(actions, payouts, 2)), actions).sum(1))
        val = play_all(make(), horizon, val_states, env_seed)[1]
        for split, x in (("test", regrets[name]), ("val", val)):
            mean, ci = mean_ci(x)
            gap, gap_ci = mean_ci(x - regrets["bayes_optimal"]) if split == "test" else (None, None)
            rows.append({"agent": name, "horizon": horizon, "split": split, "regret": mean, "ci": ci,
                         "gap": gap, "gap_ci": gap_ci, "gap_exact": exact[0] if split == "test" else None,
                         "gap_exact_ci": exact[1] if split == "test" else None})
    return regrets, rows


def test_run(run_dir: Path, test_states, refs, env_seed, agent_seed) -> dict:
    torch.set_num_threads(1)
    _, checkpoint = load_model(run_dir / "model.pt")
    cfg = checkpoint["config"]
    with (run_dir / "train_log.csv").open() as f:
        log = list(csv.DictReader(f))
    best = next(r for r in log if int(r["update"]) == checkpoint["update"])
    row = {
        "run": run_dir.name, "horizon": cfg["env"]["horizon"], "model": cfg["model"]["_target_"].split(".")[-1],
        "hidden_size": cfg["model"]["hidden_size"], "batch_size": cfg["batch_size"], "updates": cfg["updates"],
        "seed": cfg["seed"], "expected_reward": cfg["expected_reward"], "games": cfg["batch_size"] * cfg["updates"],
        "train_seconds": float(log[-1]["seconds"]), "best_update": checkpoint["update"],
        "val_greedy": float(best["val_greedy"]), "val_sampled": float(best["val_sampled"]),
    }
    path = run_dir / "model.pt"
    for mode, agent in (("greedy", RL2Agent(path, greedy=True)), ("sampled", RL2Agent(path, seed=agent_seed))):
        regret = refs["oracle"] - play_all(agent, row["horizon"], test_states, env_seed)[0]
        row[f"test_{mode}"], row[f"test_{mode}_ci"] = mean_ci(regret)
        row[f"gap_{mode}"], row[f"gap_{mode}_ci"] = mean_ci(regret - refs["bayes_optimal"])
        row[f"vs_ucb1_{mode}"], row[f"vs_ucb1_{mode}_ci"] = mean_ci(regret - refs["ucb1"])
    return row


def write_csv(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summary(rows: list[dict]) -> str:
    """Markdown table of the configs, smallest exact gap first: mean ± sd over seeds."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["horizon"], r["expected_reward"], r["batch_size"], r["updates"]].append(r)

    def cell(rs, key, digits=3):
        x = [r[key] for r in rs]
        return f"{np.mean(x):.{digits}f} ± {np.std(x, ddof=1):.{digits}f}" if len(x) > 1 else f"{x[0]:.{digits}f}"

    lines = ["| H | reward | batch | updates | games | seeds | test greedy | gap to Bayes | exact gap | vs UCB1 | test sampled |",
             "|" + "---|" * 11]
    for (h, exp, b, u), rs in sorted(groups.items(), key=lambda kv: np.mean([r["gap_exact"] for r in kv[1]])):
        lines.append(f"| {h} | {'expected' if exp else 'payout'} | {b} | {u} | {b * u / 1e6:.1f}M | "
                     f"{len(rs)} | {cell(rs, 'test_greedy')} | {cell(rs, 'gap_greedy')} | {cell(rs, 'gap_exact', 4)} | "
                     f"{cell(rs, 'vs_ucb1_greedy')} | "
                     f"{cell(rs, 'test_sampled')} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=Path, help="study directory (one subdirectory per run)")
    parser.add_argument("--episodes", type=int, default=10000)
    parser.add_argument("--task-seed", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()

    run_dirs = sorted(p.parent for p in args.root.glob("*/model.pt"))
    configs = {d: load_model(d / "model.pt")[1]["config"] for d in run_dirs}
    env_seed, agent_seed = derive_seeds(args.seed)
    runs, ref_rows = [], []
    for horizon in sorted({c["env"]["horizon"] for c in configs.values()}):
        dirs = [d for d, c in configs.items() if c["env"]["horizon"] == horizon]
        val_cfg = configs[dirs[0]]  # validation tasks are the same for every run of a study
        test_states = tasks(horizon, args.task_seed, args.episodes)
        val_states = tasks(horizon, val_cfg["val_task_seed"], val_cfg["val_games"])
        bayes_q, theta = BayesQ(*PRIOR, horizon), np.stack(test_states)
        refs, rows = references(horizon, test_states, val_states, env_seed, agent_seed, bayes_q)
        ref_rows += rows
        test = partial(test_run, test_states=test_states, refs=refs, env_seed=env_seed, agent_seed=agent_seed)
        with ProcessPoolExecutor(args.workers) as pool:
            rows = list(pool.map(test, dirs))
        for d, row in zip(dirs, rows):
            games = rl2_games(d / "model.pt", theta, horizon, env_seed)
            gap = advantages(bayes_q(counts_before(games.actions, games.payouts, 2)), games.actions).sum(1)
            row["gap_exact"], row["gap_exact_ci"] = mean_ci(gap)
        runs += rows

    write_csv(runs, args.root / "runs.csv")
    write_csv(ref_rows, args.root / "references.csv")
    for r in ref_rows:
        gap = (f"  gap to Bayes {r['gap']:+.3f} ± {r['gap_ci']:.3f}, exact {r['gap_exact']:+.4f} ± {r['gap_exact_ci']:.4f}"
               if r["gap"] is not None else "")
        print(f"{r['agent']:18s} H={r['horizon']} {r['split']:4s} regret {r['regret']:.3f} ± {r['ci']:.3f}{gap}")
    print()
    table = summary(runs)
    (args.root / "summary.md").write_text(table + "\n")
    print(table)
    print(f"\nwrote runs.csv, references.csv and summary.md to {args.root}")


if __name__ == "__main__":
    main()
