from abc import ABC, abstractmethod
from typing import Any

import numpy as np

Distribution = list[tuple[Any, float]]


class POMDP(ABC):
    """Finite-horizon POMDP (S, A, O, T, R, Z, gamma, b0), as in Algorithms for Decision Making.

    Holds both the model and a simulator: `reset` sets the hidden state, `step` advances it.
    """

    states: Any  # None when continuous
    actions: list
    observations: list
    discount: float = 1.0
    horizon: int

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)

    @abstractmethod
    def sample_initial_state(self, rng: np.random.Generator) -> Any:
        """Sample s ~ b0. Takes its own rng so the tasks don't depend on the simulator's seed."""

    @abstractmethod
    def transition(self, s, a) -> Distribution:
        """T(s' | s, a)."""

    @abstractmethod
    def observation(self, a, s_next) -> Distribution:
        """Z(o | a, s')."""

    @abstractmethod
    def reward(self, s, a) -> float:
        """Expected reward R(s, a)."""

    def is_terminal(self, s) -> bool:
        return False

    def generate(self, s, a) -> tuple[Any, Any, float]:
        """Sample (s', o, r). Override for speed, or when r depends on the outcome."""
        s_next = self._sample(self.transition(s, a))
        o = self._sample(self.observation(a, s_next))
        return s_next, o, self.reward(s, a)

    def _sample(self, dist: Distribution) -> Any:
        values, probs = zip(*dist)
        return values[self.rng.choice(len(values), p=probs)]

    def reset(self, state) -> None:
        self.state = state
        self.t = 0

    def step(self, action) -> tuple[Any, float, bool]:
        self.state, obs, reward = self.generate(self.state, action)
        self.t += 1
        return obs, reward, self.t == self.horizon or self.is_terminal(self.state)
