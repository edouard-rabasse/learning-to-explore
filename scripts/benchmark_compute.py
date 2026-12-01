"""Compute cost of the agents: offline (DP solve, RL2 training) and online (time per decision).

    uv run python scripts/benchmark_compute.py --out final_submission/figures

Run it on an idle machine: other jobs on the CPU or the GPU inflate every number.
- compute_dp.csv: belief states C(H + 2K, 2K) and solve time of backward induction. The sizes too
  large to solve get the time extrapolated from the largest solve of the same K (time per state).
- compute_train.csv: RL2 training time per update (batch 8192, on the default device), and the cost
  of the config picked by each study.
- compute_online.csv: time per decision on one CPU thread, one game at a time, for each agent.
"""

import argparse
import csv
import time
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir

from l2e.agents import EpsilonGreedyAgent, ThompsonSamplingAgent, UCB1Agent
from l2e.bandit import BernoulliBandit
from l2e.dp import BanditBeliefMDP, BayesOptimalBanditAgent, backward_induction, n_belief_states
from l2e.evaluate import CONF, play
from l2e.protocol import best_runs, tasks
from l2e.rl2 import RL2Agent
from l2e.train import train

SOLVED = [(2, 20), (2, 50), (2, 100), (3, 10), (3, 20), (3, 30)]
EXTRAPOLATED = [(3, 50), (3, 100), (4, 100)]
TRAINED = {(2, 20): "multirun/2026-11-22_rl2_h20", (2, 50): "multirun/2026-11-30_rl2_h50",
           (2, 100): "multirun/2026-11-30_rl2_h100", (3, 20): "multirun/2026-11-30_k3_h20",
           (3, 50): "multirun/2026-11-30_k3_h50"}


def benchmark_dp() -> list[dict]:
    rows, per_state = [], {}
    for arms, horizon in SOLVED:
        start = time.perf_counter()
        backward_induction(BanditBeliefMDP(BernoulliBandit([1.0] * arms, [1.0] * arms, horizon)))
        seconds = time.perf_counter() - start
        per_state[arms] = seconds / n_belief_states(arms, horizon)
        rows.append({"arms": arms, "horizon": horizon, "states": n_belief_states(arms, horizon), "seconds": seconds,
                     "measured": True})
    for arms, horizon in EXTRAPOLATED:
        states = n_belief_states(arms, horizon)
        rows.append({"arms": arms, "horizon": horizon, "states": states,
                     "seconds": states * per_state.get(arms, max(per_state.values())), "measured": False})
    return rows


def benchmark_training(updates=50) -> list[dict]:
    rows = []
    for (arms, horizon), study in TRAINED.items():
        prior = f"[{','.join(['1'] * arms)}]"
        with initialize_config_dir(config_dir=str(CONF), version_base=None):
            cfg = compose("train", overrides=[f"env.alphas={prior}", f"env.betas={prior}", f"env.horizon={horizon}",
                                              f"updates={updates}", f"val_every={10 * updates}", "val_games=100"])
        out = Path("/tmp") / f"l2e_benchmark_k{arms}_h{horizon}"
        out.mkdir(exist_ok=True)
        ms = train(cfg, out)[-1]["seconds"] / updates * 1000
        try:
            picked = torch.load(best_runs(Path(study))[0], map_location="cpu", weights_only=True)["config"]["updates"]
        except FileNotFoundError:
            picked = None
        rows.append({"arms": arms, "horizon": horizon, "batch_size": cfg.batch_size, "ms_per_update": ms,
                     "games_per_second": cfg.batch_size / ms * 1000, "picked_updates": picked,
                     "training_minutes": picked * ms / 60000 if picked else None})
    return rows


def benchmark_online(horizon, episodes) -> list[dict]:
    torch.set_num_threads(1)
    prior = ([1.0, 1.0], [1.0, 1.0])
    pomdp = BernoulliBandit(*prior, horizon, seed=0)
    theta = tasks(*prior, horizon, episodes)
    bayes = BayesOptimalBanditAgent()
    bayes.reset(pomdp)  # the solve is offline: not timed here
    agents = {
        "Bayes-optimal": bayes,
        "UCB1": UCB1Agent(c=0.2),
        "Thompson sampling": ThompsonSamplingAgent(seed=0),
        "epsilon-greedy": EpsilonGreedyAgent(epsilon=0.275, decay=0.5, seed=0),
        "RL2 (GRU 64)": RL2Agent(best_runs(Path(TRAINED[2, 20]))[0], greedy=True),
    }
    rows = []
    for name, agent in agents.items():
        play(agent, pomdp, theta[0])  # warm-up
        start = time.perf_counter()
        for s in theta:
            play(agent, pomdp, s)
        rows.append({"agent": name, "horizon": horizon,
                     "us_per_decision": (time.perf_counter() - start) / (episodes * horizon) * 1e6})
    return rows


def write_csv(rows, path):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print("  " + ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--horizon", type=int, default=20, help="horizon of the online benchmark")
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--out", type=Path, default=Path("final_submission/figures"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("dp", benchmark_dp()), ("train", benchmark_training()),
                       ("online", benchmark_online(args.horizon, args.episodes))):
        print(name)
        write_csv(rows, args.out / f"compute_{name}.csv")


if __name__ == "__main__":
    main()
