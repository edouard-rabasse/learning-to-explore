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
    Random arm is chosen with probability epsilon
    This probability decays over time with factor decay.
    """

    def __init__(self, epsilon=0.2, decay=1.0, seed=None):
        self.epsilon = epsilon
        self.decay = decay
        self.rng = np.random.default_rng(seed)

    def reset(self, pomdp):
        super().reset(pomdp)
        self.alpha = pomdp.alphas.copy()
        self.beta = pomdp.betas.copy()

    def act(self):
        explore_prob = self.epsilon * self.decay ** self.pomdp.t
        if self.rng.random() < explore_prob:
            actions = self.pomdp.actions
            return actions[self.rng.integers(len(actions))]
        else:
            mean = self.alpha / (self.alpha + self.beta)
            return int(np.argmax(mean))
        
    def update(self, action, obs, reward):
        self.alpha[action] += obs
        self.beta[action] += 1 - obs


class ThompsonSamplingAgent(Agent):
    """Thompson Sampling agent. 
    Draw a plausible theta for each arm from the posterior
    Pull greedy option. 
    """

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def reset(self, pomdp):
        super().reset(pomdp)
        self.alpha = pomdp.alphas.copy()
        self.beta = pomdp.betas.copy()

    def act(self):
        theta_sample = self.rng.beta(self.alpha, self.beta)
        return int(np.argmax(theta_sample))
        
    def update(self, action, obs, reward):
        self.alpha[action] += obs
        self.beta[action] += 1 - obs

