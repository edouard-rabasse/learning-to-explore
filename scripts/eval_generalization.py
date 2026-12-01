"""Generalization of RL2 outside its training distribution: prior shift, horizon shift, 3 arms.

    uv run python scripts/eval_generalization.py --out final_submission/figures

(a) Prior shift, H = 20. RL2 trained on Beta(1, 1) plays tasks from another prior. Hypothesis:
    it implements the Bayes-optimal policy of its training prior. References: the Bayes-optimal
    agent of the true prior, the one of the training prior (a misspecified Bayes agent), and RL2
    retrained on the true prior. Decisive test: on the decisions where the two Bayes agents
    disagree, which one does RL2 follow? On an asymmetric prior, the tie-break of the training
    prior matters (greedy RL2 starts with arm 1, the Bayes agent with arm 0), so the misspecified
    Bayes agent is also played with ties toward arm 1.
(b) Horizon shift: RL2 trained at H = 20 plays H = 10, 50 and 100 (it reads t / H), next to RL2
    trained at that horizon.
(c) 3 arms: RL2 retrained with 3 arms, against Bayes-optimal (H = 20 only: at H = 50 its belief
    MDP has 32M states), tuned UCB1 and epsilon-greedy, and Thompson sampling.

Every agent plays the same games (protocol.py): 3 seeds x --episodes games per setting, and
regrets are paired with the oracle and with the reference agent of the setting. The seeds replay the
same tasks, so intervals are over tasks.
Writes generalization.csv, prior_shift.csv (decision analysis) and prior_shift.pdf/.png.
"""

import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from l2e.agents import Agent, EpsilonGreedyAgent, ThompsonSamplingAgent, UCB1Agent
from l2e.dp import BayesOptimalBanditAgent, n_belief_states
from l2e.evaluate import derive_seeds
from l2e.protocol import (
    BayesQ,
    advantages,
    best_runs,
    counts_before,
    mean_ci,
    optimal,
    oracle_rewards,
    play_recorded,
    rl2_games,
    seed_means,
    tasks,
    ties,
)
from l2e.report import AGENTS, STYLE, save

sys.path.insert(0, str(Path(__file__).parent))
from grid_search import best_configs

TRAIN_PRIOR = ([1.0, 1.0], [1.0, 1.0])
PRIORS = {  # name: (alphas, betas), one Beta per arm
    "uniform": TRAIN_PRIOR,
    "asym": ([2.0, 1.0], [1.0, 2.0]),
    "low": ([1.0, 1.0], [5.0, 5.0]),
    "high": ([5.0, 5.0], [1.0, 1.0]),
    "concentrated": ([5.0, 5.0], [5.0, 5.0]),
    "extreme": ([0.5, 0.5], [0.5, 0.5]),
}
LABELS = {
    "uniform": "Beta(1,1)\n(training)", "asym": "Beta(2,1)\nBeta(1,2)", "low": "Beta(1,5)",
    "high": "Beta(5,1)", "concentrated": "Beta(5,5)", "extreme": "Beta(.5,.5)",
}
RUNS = Path("multirun")
H20 = RUNS / "2026-11-22_rl2_h20"
STUDIES = {50: RUNS / "2026-11-30_rl2_h50", 100: RUNS / "2026-11-30_rl2_h100"}
PRIOR_SHIFT = RUNS / "2026-11-30_prior_shift"
K3 = {20: RUNS / "2026-11-30_k3_h20", 50: RUNS / "2026-11-30_k3_h50"}
MAX_DP_STATES = 5_000_000


class Flipped(Agent):
    """Plays `agent` with the two arms swapped. With a symmetric prior, it is the same policy with its ties
    broken toward arm 1 instead of arm 0, as greedy RL2 does at its first pull."""

    def __init__(self, agent):
        self.agent = agent

    def reset(self, pomdp):
        super().reset(pomdp)
        self.agent.reset(pomdp)

    def act(self):
        return 1 - self.agent.act()

    def update(self, action, obs, reward):
        self.agent.update(1 - action, obs, reward)


def try_best_runs(study: Path) -> list[Path]:
    try:
        return best_runs(study)
    except FileNotFoundError:
        print(f"  (no finished runs in {study}, skipped)")
        return []


def play_setting(prior, horizon, agents: dict, rl2: dict, seeds, episodes) -> dict:
    """{agent: (per-game regrets, actions, payouts)}, pooled over seeds. RL2 model i plays seed i."""
    played = {name: [] for name in [*agents, *rl2]}
    for i, seed in enumerate(seeds):
        env_seed, agent_seed = derive_seeds(seed)
        theta = tasks(*prior, horizon, episodes)
        best = oracle_rewards(*prior, horizon, theta, env_seed)
        for name, make in agents.items():
            actions, payouts = play_recorded(make(agent_seed), *prior, horizon, theta, env_seed)
            played[name].append((best - payouts.sum(1), actions, payouts))
        for name, checkpoints in rl2.items():
            g = rl2_games(checkpoints[i % len(checkpoints)], theta, horizon, env_seed)
            played[name].append((best - g.payouts.sum(1), g.actions, g.payouts))
    return {name: tuple(map(np.concatenate, zip(*runs))) for name, runs in played.items()}


def rows_of(experiment, setting, results, reference, replicates, bayes_q=None) -> list[dict]:
    """Regret, paired gap to the reference, and, with the Q-values of the Bayes-optimal agent of the
    true prior, the exact gap to it (protocol.advantages). The games are `replicates` replicates of the
    same tasks (play_setting), and intervals are over tasks."""
    rows = []
    for name, (regret, actions, payouts) in results.items():
        mean, ci = mean_ci(regret, replicates)
        gap, gap_ci = (mean_ci(regret - results[reference][0], replicates) if reference in results
                       else (np.nan, np.nan))
        exact, exact_ci, seeds = np.nan, np.nan, ""
        if bayes_q:
            loss = advantages(bayes_q(counts_before(actions, payouts, len(bayes_q.mdp.actions))), actions).sum(1)
            (exact, exact_ci), seeds = mean_ci(loss, replicates), seed_means(loss, replicates)
        rows.append({"experiment": experiment, "setting": setting, "agent": name, "regret": mean, "ci": ci,
                     "reference": reference, "gap": gap, "gap_ci": gap_ci, "gap_exact": exact, "gap_exact_ci": exact_ci,
                     "seed_gaps_exact": seeds})
        print(f"  {setting:12s} {name:28s} regret {mean:.3f} ± {ci:.3f}   gap to {reference} {gap:+.3f} ± {gap_ci:.3f}"
              + (f"   exact {exact:+.4f} ± {exact_ci:.4f}" if bayes_q else ""))
    return rows


def decisions(actions, payouts, q_true, q_train) -> dict:
    """Which Bayes agent RL2 follows, on the decisions where the two strictly disagree, and how much of its exact
    gap comes from the ties of the training prior (e.g. the first pull): any choice there is Bayes-optimal in
    training, so it is a convention, not a mistake."""
    counts = counts_before(actions, payouts, 2)
    qt, qr = q_true(counts), q_train(counts)
    best_true, best_train = qt.argmax(-1), qr.argmax(-1)
    contested = ~ties(qt) & ~ties(qr) & (best_true != best_train)
    loss, tied = advantages(qt, actions), ties(qr)
    return {
        "decisions": actions.size,
        "gap_at_train_ties": loss[tied].sum() / len(actions),
        "gap_elsewhere": loss[~tied].sum() / len(actions),
        "contested": contested.mean(),
        "follows_train": optimal(qr, actions)[contested].mean() if contested.any() else np.nan,
        "follows_true": optimal(qt, actions)[contested].mean() if contested.any() else np.nan,
        "optimal_true": optimal(qt, actions).mean(),
        "optimal_train": optimal(qr, actions).mean(),
    }


def prior_shift(seeds, episodes) -> tuple[list[dict], list[dict]]:
    zero_shot = best_runs(H20)
    q_train = BayesQ(*TRAIN_PRIOR, 20)
    rows, analysis = [], []
    for name, prior in PRIORS.items():
        agents = {"bayes_true": lambda _: BayesOptimalBanditAgent()}
        rl2 = {"rl2_zero_shot": zero_shot}
        if name != "uniform":
            agents["bayes_train_prior"] = lambda _: BayesOptimalBanditAgent(*TRAIN_PRIOR)
            if prior[0][0] != prior[0][1] or prior[1][0] != prior[1][1]:  # the tie-break matters
                agents["bayes_train_prior_flipped"] = lambda _: Flipped(BayesOptimalBanditAgent(*TRAIN_PRIOR))
            if retrained := try_best_runs(PRIOR_SHIFT / name):
                rl2["rl2_retrained"] = retrained
        results = play_setting(prior, 20, agents, rl2, seeds, episodes)
        q_true = BayesQ(*prior, 20)
        rows += rows_of("prior_shift", name, results, "bayes_true", len(seeds), q_true)
        for agent, (_, actions, payouts) in results.items():
            if agent != "bayes_true" and name != "uniform":
                a = {"prior": name, "agent": agent, **decisions(actions, payouts, q_true, q_train)}
                analysis.append(a)
                print(f"  {'':12s} {agent:28s} gap {a['gap_at_train_ties']:.4f} at the ties of the training prior "
                      f"+ {a['gap_elsewhere']:.4f} elsewhere; contested {a['contested']:.1%} of decisions, "
                      f"follows the training prior on {a['follows_train']:.1%} of them")
    return rows, analysis


def horizon_shift(seeds, episodes, tuned) -> list[dict]:
    zero_shot = best_runs(H20)
    rows = []
    for horizon in (10, 50, 100):
        bayes = BayesOptimalBanditAgent()  # solves once, at its first game
        agents = {"bayes_optimal": lambda _, b=bayes: b}
        if (2, horizon, "ucb1") in tuned:
            agents["ucb1"] = lambda _, c=tuned[2, horizon, "ucb1"]["c"]: UCB1Agent(c=c)
        rl2 = {"rl2_trained_H20": zero_shot}
        if horizon in STUDIES and (trained := try_best_runs(STUDIES[horizon])):
            rl2[f"rl2_trained_H{horizon}"] = trained
        rows += rows_of("horizon_shift", f"H={horizon}", play_setting(TRAIN_PRIOR, horizon, agents, rl2, seeds, episodes),
                        "bayes_optimal", len(seeds), BayesQ(*TRAIN_PRIOR, horizon))
    return rows


def three_arms(seeds, episodes, tuned) -> list[dict]:
    prior = ([1.0] * 3, [1.0] * 3)
    rows = []
    for horizon, study in K3.items():
        agents = {"thompson_sampling": lambda s: ThompsonSamplingAgent(seed=s)}
        if (3, horizon, "ucb1") in tuned:
            agents["ucb1"] = lambda _, c=tuned[3, horizon, "ucb1"]["c"]: UCB1Agent(c=c)
        if (3, horizon, "epsilon_greedy") in tuned:
            agents["epsilon_greedy"] = lambda s, p=tuned[3, horizon, "epsilon_greedy"]: EpsilonGreedyAgent(**p, seed=s)
        solvable = n_belief_states(3, horizon) <= MAX_DP_STATES
        if solvable:
            bayes = BayesOptimalBanditAgent()
            agents["bayes_optimal"] = lambda _, b=bayes: b
        rl2 = {"rl2": runs} if (runs := try_best_runs(study)) else {}
        rows += rows_of("three_arms", f"K=3, H={horizon}", play_setting(prior, horizon, agents, rl2, seeds, episodes),
                        "bayes_optimal" if solvable else "ucb1", len(seeds), BayesQ(*prior, horizon) if solvable else None)
    return rows


def plot_prior_shift(rows, width) -> plt.Figure:
    """Log scale: the gaps go from 0.002 (RL2 retrained) to 0.6, and the reference, Bayes-optimal of the
    true prior, is 0 by definition."""
    styles = {  # agent: (label, color, marker, filled)
        "bayes_train_prior": ("Bayes-optimal, training prior", AGENTS["bayes_optimal"][1], "o", False),
        "bayes_train_prior_flipped": ("same, ties toward arm 1 (as RL$^2$)", AGENTS["bayes_optimal"][1], "s", True),
        "rl2_zero_shot": (r"RL$^2$ trained on Beta(1,1)", AGENTS["rl2"][1], "v", True),
        "rl2_retrained": (r"RL$^2$ retrained on the test prior", "#a52a29", "D", False),
    }
    priors = list(PRIORS)
    fig, ax = plt.subplots(figsize=(width, 2.6))
    for k, (agent, (label, color, marker, filled)) in enumerate(styles.items()):
        pts = [(priors.index(r["setting"]), r["gap_exact"], r["gap_exact_ci"]) for r in rows
               if r["experiment"] == "prior_shift" and r["agent"] == agent]
        if not pts:
            continue
        x, y, ci = map(np.array, zip(*pts))
        ax.errorbar(x + (k - 1.5) * 0.15, y, yerr=ci, linestyle="none", marker=marker, color=color,
                    markersize=4.5 if filled else 4, markeredgewidth=0.4 if filled else 1,
                    markerfacecolor=color if filled else "white", markeredgecolor="white" if filled else color,
                    label=label)
    ax.set_yscale("log")
    ticks = [0.003, 0.01, 0.03, 0.1, 0.3]
    ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xticks(range(len(priors)), [LABELS[p] for p in priors], fontsize=6)
    ax.set_xlim(-0.5, len(priors) - 0.5)
    ax.set_xlabel("Test prior (both arms unless stated)")
    ax.set_ylabel("Regret above Bayes-optimal\nof the true prior")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=6, frameon=False)
    return fig


def write_csv(rows, path):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--episodes", type=int, default=10000, help="games per seed")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--grid", type=Path, nargs="+", default=[RUNS / "grid_search/grid_search.csv",
                                                                  RUNS / "grid_search/grid_search_k3.csv"])
    parser.add_argument("--only", nargs="+", default=["prior", "horizon", "arms"])
    parser.add_argument("--out", type=Path, default=Path("final_submission/figures"))
    parser.add_argument("--width", type=float, default=5.5)
    parser.add_argument("--replot", action="store_true", help="only redraw the figure from generalization.csv")
    args = parser.parse_args()

    if args.replot:
        with (args.out / "generalization.csv").open() as f:
            rows = [{k: float(v) if k.startswith("gap_exact") else v for k, v in r.items()} for r in csv.DictReader(f)]
        plt.style.use(STYLE)
        save(plot_prior_shift(rows, args.width), args.out / "prior_shift")
        return

    tuned = best_configs(*[p for p in args.grid if p.exists()])
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    if "prior" in args.only:
        print("(a) prior shift, H = 20")
        shift_rows, analysis = prior_shift(args.seeds, args.episodes)
        rows += shift_rows
        write_csv(analysis, args.out / "prior_shift.csv")
        plt.style.use(STYLE)
        save(plot_prior_shift(shift_rows, args.width), args.out / "prior_shift")
    if "horizon" in args.only:
        print("(b) horizon shift")
        rows += horizon_shift(args.seeds, args.episodes, tuned)
    if "arms" in args.only:
        print("(c) 3 arms")
        rows += three_arms(args.seeds, args.episodes, tuned)
    write_csv(rows, args.out / "generalization.csv")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
