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
