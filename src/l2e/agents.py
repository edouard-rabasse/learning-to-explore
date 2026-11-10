from abc import ABC, abstractmethod

import numpy as np

from l2e.pomdp import POMDP


class Agent(ABC):
    """A policy for a POMDP: acts from its belief (or history), then updates it after each step."""

    def reset(self, pomdp: POMDP) -> None:
        self.pomdp = pomdp

    @abstractmethod
    def act(self): ...

    def update(self, action, obs, reward) -> None:
        pass


class FixedActionAgent(Agent):
    def __init__(self, action):
        self.action = action

    def act(self):
        return self.action


class RandomAgent(Agent):
    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def act(self):
        actions = self.pomdp.actions
        return actions[self.rng.integers(len(actions))]


class BanditOracleAgent(Agent):
    """Cheats by reading the hidden theta: an upper bound for any bandit agent."""

    def act(self):
        return int(np.argmax(self.pomdp.state))


class UCB1Agent(Agent):
    """UCB1 on the Beta posterior
    The prior pseudo-counts
    avoid dividing by zero, so arms need no initial pull.
    """

    def __init__(self, c=1.0):
        self.c = c

    def reset(self, pomdp):
        super().reset(pomdp)
        self.alpha = pomdp.alphas.copy()
        self.beta = pomdp.betas.copy()

    def act(self):
        n = self.alpha + self.beta
        return int(np.argmax(self.alpha / n + self.c * np.sqrt(np.log(n.sum()) / n)))

    def update(self, action, obs, reward):
        self.alpha[action] += obs
        self.beta[action] += 1 - obs


class EpsilonGreedyAgent(Agent):
    """Epsilon Greedy agent. 
    Random arm is choosen with probability e
    This probabability decays over time with factor a. 
    """

    def __init__(self, e=0.2, a = 1.0, seed=None):
        self.e = e
        self.a = a
        self.rng = np.random.default_rng(seed)

    def reset(self, pomdp):
        super().reset(pomdp)
        self.alpha = pomdp.alphas.copy()
        self.beta = pomdp.betas.copy()

    def act(self):
        eps = self.e * self.a ** self.pomdp.t
        if self.rng.random() < eps:
            actions = self.pomdp.actions
            return actions[self.rng.integers(len(actions))]
        else:
            mean = self.alpha / (self.alpha + self.beta)
            return int(np.argmax(mean))
        
    def update(self, action, obs, reward):
        self.alpha[action] += obs
        self.beta[action] += 1 - obs

