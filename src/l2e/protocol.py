"""The test protocol of the reported results, shared by the scripts that make them.

Tasks are drawn from the prior with task_seed 0 (validation and tuning use task_seed 1). Seed s
gives the simulator's and the agents' seeds (derive_seeds), and every agent plays the same tasks
with the same payout draws, so regrets pair game by game with the oracle and with each other.
The seeds replay the same tasks, so intervals are over tasks: a task's replicates are averaged first.
"""

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from l2e.agents import Agent, BanditOracleAgent
from l2e.bandit import BernoulliBandit
from l2e.dp import BanditBeliefMDP, backward_induction, q_values
from l2e.evaluate import evaluate
from l2e.rl2 import load_model, play_games

Z = 1.96  # 95% confidence intervals


def tasks(alphas, betas, horizon, n, task_seed=0) -> np.ndarray:
    """theta of n games, shape (n, n_arms): the same draws as BernoulliBandit.sample_initial_state."""
    rng = np.random.default_rng(task_seed)
    bandit = BernoulliBandit(alphas, betas, horizon)
    return np.stack([bandit.sample_initial_state(rng) for _ in range(n)])


def mean_ci(x, replicates=1) -> tuple[float, float]:
    """Mean and 95% CI of per-game values. x holds `replicates` replicates of the same tasks, one after
    the other: they are correlated, so each task is averaged over its replicates before the CI."""
    x = np.asarray(x, dtype=float).reshape(replicates, -1).mean(0)
    return float(x.mean()), float(Z * x.std(ddof=1) / np.sqrt(len(x)))


def seed_means(x, replicates) -> str:
    """The mean of each replicate (seed), e.g. '0.0033;0.0028;0.0037': for RL2, the spread over training seeds."""
    return ";".join(f"{m:.4g}" for m in np.asarray(x, dtype=float).reshape(replicates, -1).mean(1))


def total_rewards(agent: Agent, alphas, betas, horizon, theta, env_seed) -> np.ndarray:
    return evaluate(agent, BernoulliBandit(alphas, betas, horizon, seed=env_seed), theta).sum(axis=1)


def play_recorded(agent: Agent, alphas, betas, horizon, theta, env_seed) -> tuple[np.ndarray, np.ndarray]:
    """Actions and payouts (n, H) of the games of total_rewards, for advantages()."""
    pomdp = BernoulliBandit(alphas, betas, horizon, seed=env_seed)
    actions, payouts = np.zeros((2, len(theta), horizon), dtype=np.int64)
    for i, s in enumerate(theta):
        pomdp.reset(s)
        agent.reset(pomdp)
        for t in range(horizon):
            actions[i, t] = agent.act()
            payouts[i, t], reward, _ = pomdp.step(actions[i, t])
            agent.update(actions[i, t], payouts[i, t], reward)
    return actions, payouts


def oracle_rewards(alphas, betas, horizon, theta, env_seed) -> np.ndarray:
    return total_rewards(BanditOracleAgent(), alphas, betas, horizon, theta, env_seed)


def uniforms(n, horizon, env_seed) -> np.ndarray:
    """The payout draws of BernoulliBandit(seed=env_seed) over n games (see rl2.play_games)."""
    return np.random.default_rng(env_seed).random((n, horizon))


def rl2_games(checkpoint: Path, theta, horizon, env_seed):
    torch.set_num_threads(1)
    return play_games(load_model(checkpoint)[0], theta, uniforms(len(theta), horizon, env_seed))


def best_runs(study: Path, expected_reward=False) -> list[Path]:
    """Checkpoints of the config of a study with the lowest validation regret (mean over its seeds),
    one per seed: the config is picked on the validation tasks, never on the test tasks."""
    groups = defaultdict(list)
    for path in sorted(study.glob("*/model.pt")):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        cfg = checkpoint["config"]
        if cfg["expected_reward"] == expected_reward and finished(path.parent, cfg["updates"]):
            groups[cfg["batch_size"], cfg["updates"]].append((cfg["seed"], checkpoint["val_regret"], path))
    if not groups:
        raise FileNotFoundError(f"no finished run in {study}")
    runs = min(groups.values(), key=lambda g: np.mean([v for _, v, _ in g]))
    return [path for _, _, path in sorted(runs)]


def finished(run_dir: Path, updates: int) -> bool:
    """A training run is finished when its log reaches its last update (model.pt exists before)."""
    with (run_dir / "train_log.csv").open() as f:
        last = f.readlines()[-1]
    return int(last.split(",")[0]) == updates


def counts_before(actions, payouts, n_arms) -> np.ndarray:
    """Belief counts (w0, l0, w1, l1, ...) before each action, shape (n, H, 2 * n_arms)."""
    n, horizon = actions.shape
    pulls = np.zeros((n, horizon, 2 * n_arms), dtype=np.int64)
    pulls[np.arange(n)[:, None], np.arange(horizon), 2 * actions + 1 - payouts] = 1
    return np.cumsum(pulls, axis=1) - pulls


class BayesQ:
    """Q-values of the Bayes-optimal policy of a prior, looked up by (t, counts)."""

    def __init__(self, alphas, betas, horizon):
        self.mdp = BanditBeliefMDP(BernoulliBandit(alphas, betas, horizon))
        self.values = backward_induction(self.mdp).values
        self.cache = {}

    def __call__(self, counts: np.ndarray) -> np.ndarray:
        """Q_t(s, a) for counts of shape (n, H, 2K): shape (n, H, K)."""
        n, horizon, _ = counts.shape
        q = np.zeros((n, horizon, len(self.mdp.actions)))
        for t in range(horizon):
            for i, s in enumerate(map(tuple, counts[:, t].tolist())):
                if (t, s) not in self.cache:
                    self.cache[t, s] = q_values(self.mdp, self.values, t, s)
                q[i, t] = self.cache[t, s]
        return q


def advantages(q: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """Bayes-optimal advantage max_b Q*(s, b) - Q*(s, a) >= 0 of each action. Summed over a game,
    its mean is exactly the expected regret above Bayes-optimal of the policy that played the
    games, for any policy that acts on its history, even at random (performance difference lemma:
    under the prior, the next payout given the history is the posterior predictive). Not for the
    oracle, which reads theta. It has no payout noise, so it is far more precise than the
    difference of two measured regrets."""
    return q.max(-1) - np.take_along_axis(q, actions[..., None], axis=-1)[..., 0]


def optimal(q: np.ndarray, actions: np.ndarray, tol=1e-9) -> np.ndarray:
    """Whether each action is one of the optimal actions of its Q-values."""
    chosen = np.take_along_axis(q, actions[..., None], axis=-1)[..., 0]
    return chosen >= q.max(-1) - tol


def ties(q: np.ndarray, tol=1e-9) -> np.ndarray:
    """Decisions where several actions are optimal: every policy that picks one of them is optimal."""
    return (q >= q.max(-1, keepdims=True) - tol).sum(-1) > 1
