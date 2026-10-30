import numpy as np

from aa228.pomdp import POMDP


class BernoulliBandit(POMDP):
    """Bernoulli bandit as a POMDP.

    The hidden state is theta, the payout probability of each arm, drawn from independent
    Beta priors and fixed during a game. Pulling arm a pays 1 with probability theta[a],
    and the observation is that payout.
    """

    states = None  # theta in [0, 1]^n_arms
    observations = [0, 1]

    def __init__(self, alphas=(1.0, 1.0), betas=(1.0, 1.0), horizon=20, seed=None):
        super().__init__(seed)
        self.alphas = np.asarray(alphas, dtype=float)
        self.betas = np.asarray(betas, dtype=float)
        self.actions = list(range(len(self.alphas)))
        self.horizon = horizon

    def sample_initial_state(self) -> np.ndarray:
        return self.rng.beta(self.alphas, self.betas)

    def transition(self, s, a):
        return [(s, 1.0)]

    def observation(self, a, s_next):
        return [(1, s_next[a]), (0, 1 - s_next[a])]

    def reward(self, s, a) -> float:
        return s[a]

    def generate(self, s, a):
        payout = int(self.rng.random() < s[a])
        return s, payout, payout
