import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Hashable

from l2e.agents import Agent
from l2e.bandit import BernoulliBandit
from l2e.pomdp import Distribution


class MDP(ABC):
    """Finite-horizon MDP with discrete, hashable states, solved exactly by `backward_induction`."""

    actions: list
    discount: float = 1.0
    horizon: int
    initial_state: Hashable

    @abstractmethod
    def transition(self, s, a) -> Distribution:
        """T(s' | s, a)."""

    @abstractmethod
    def reward(self, s, a) -> float:
        """Expected reward R(s, a)."""


@dataclass
class Solution:
    values: list[dict]  # values[t][s]: optimal expected return from s with horizon - t steps to go
    policy: list[dict]  # policy[t][s]: optimal action in s at step t

    @property
    def n_states(self) -> int:
        return sum(len(layer) for layer in self.values)


def reachable_states(mdp: MDP) -> list[set]:
    """States reachable from the initial state at each step t = 0..horizon."""
    layers = [{mdp.initial_state}]
    for _ in range(mdp.horizon):
        layers.append({s2 for s in layers[-1] for a in mdp.actions for s2, _ in mdp.transition(s, a)})
    return layers


def backward_induction(mdp: MDP) -> Solution:
    """U_t(s) = max_a R(s, a) + gamma * sum_s' T(s' | s, a) U_{t+1}(s'), with U_horizon = 0."""
    layers = reachable_states(mdp)
    values = [{} for _ in layers]
    values[-1] = dict.fromkeys(layers[-1], 0.0)
    policy = [{} for _ in range(mdp.horizon)]
    for t in reversed(range(mdp.horizon)):
        for s in layers[t]:
            q = q_values(mdp, values, t, s)
            best = max(range(len(q)), key=q.__getitem__)
            values[t][s], policy[t][s] = q[best], mdp.actions[best]
    return Solution(values, policy)


def q_values(mdp: MDP, values: list[dict], t, s) -> list[float]:
    """Q_t(s, a) = R(s, a) + gamma * sum_s' T(s' | s, a) U_{t+1}(s'), for every action."""
    return [mdp.reward(s, a) + mdp.discount * sum(p * values[t + 1][s2] for s2, p in mdp.transition(s, a))
            for a in mdp.actions]


def n_belief_states(n_arms: int, horizon: int) -> int:
    """Number of count states (w0, l0, w1, l1, ...) with at most `horizon` pulls: C(H + 2K, 2K)."""
    return math.comb(horizon + 2 * n_arms, 2 * n_arms)


class BanditBeliefMDP(MDP):
    """Belief MDP of a Bernoulli bandit with Beta priors.

    The belief is fully described by the win and loss counts of each arm, so the state is
    s = (w0, l0, w1, l1, ...). Arm a wins with its posterior mean (alpha_a + w_a) / (alpha_a + beta_a + w_a + l_a).
    """

    def __init__(self, bandit: BernoulliBandit):
        self.alphas, self.betas = bandit.alphas.tolist(), bandit.betas.tolist()
        self.actions = bandit.actions
        self.horizon = bandit.horizon
        self.discount = bandit.discount
        self.initial_state = (0,) * (2 * len(self.actions))

    def win_probability(self, s, a) -> float:
        wins, losses = s[2 * a], s[2 * a + 1]
        return (self.alphas[a] + wins) / (self.alphas[a] + self.betas[a] + wins + losses)

    def update(self, s, a, payout) -> tuple:
        """Belief update after pulling arm a and observing `payout`."""
        s = list(s)
        s[2 * a + 1 - payout] += 1
        return tuple(s)

    def transition(self, s, a):
        p = self.win_probability(s, a)
        return [(self.update(s, a, 1), p), (self.update(s, a, 0), 1 - p)]

    def reward(self, s, a):
        return self.win_probability(s, a)


class BayesOptimalBanditAgent(Agent):
    """Exact Bayes-optimal bandit policy: solves the belief MDP once, then tracks its counts and looks up actions."""

    def __init__(self, alphas=None, betas=None):
        """alphas, betas: the prior it assumes, the environment's by default. Another prior gives
        the Bayes-optimal agent of a wrong prior."""
        self.prior = None if alphas is None else (tuple(alphas), tuple(betas))
        self.key = None

    def reset(self, pomdp):
        super().reset(pomdp)
        alphas, betas = self.prior or (tuple(pomdp.alphas), tuple(pomdp.betas))
        key = (alphas, betas, pomdp.horizon, pomdp.discount)
        if key != self.key:  # solve only when the bandit changes, not every episode
            self.mdp = BanditBeliefMDP(BernoulliBandit(alphas, betas, pomdp.horizon))
            self.solution = backward_induction(self.mdp)
            self.key = key
        self.s, self.t = self.mdp.initial_state, 0

    def act(self):
        return self.solution.policy[self.t][self.s]

    def update(self, action, obs, reward):
        self.s = self.mdp.update(self.s, action, obs)
        self.t += 1
