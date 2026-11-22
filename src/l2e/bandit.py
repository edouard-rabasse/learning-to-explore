import numpy as np
import torch

from l2e.pomdp import POMDP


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

    def sample_initial_state(self, rng) -> np.ndarray:
        return rng.beta(self.alphas, self.betas)

    def transition(self, s, a):
        return [(s, 1.0)]

    def observation(self, a, s_next):
        return [(1, s_next[a]), (0, 1 - s_next[a])]

    def reward(self, s, a) -> float:
        return s[a]

    def generate(self, s, a):
        payout = int(self.rng.random() < s[a])
        return s, payout, payout


class BatchedBandit:
    """The same Bernoulli bandit, playing many games at once in torch, for training.

    Row i of theta is the hidden state of game i. Same reset / step shape as a POMDP,
    with a batch dimension: step pulls arm actions[i] in game i.
    """

    def __init__(self, alphas, betas, horizon, discount=1.0, device="cpu", seed=None):
        self.alphas = np.asarray(alphas, dtype=float)
        self.betas = np.asarray(betas, dtype=float)
        self.n_actions = len(self.alphas)
        self.horizon = horizon
        self.discount = discount
        self.device = device
        self.generator = torch.Generator(device)
        if seed is None:
            self.generator.seed()
        else:
            self.generator.manual_seed(seed)

    @classmethod
    def from_pomdp(cls, bandit: BernoulliBandit, device="cpu", seed=None) -> "BatchedBandit":
        return cls(bandit.alphas, bandit.betas, bandit.horizon, bandit.discount, device, seed)

    def sample_tasks(self, n, rng: np.random.Generator) -> torch.Tensor:
        """n thetas from the prior, shape (n, n_actions): the same draws as n calls to
        BernoulliBandit.sample_initial_state(rng)."""
        theta = rng.beta(self.alphas, self.betas, size=(n, self.n_actions))
        return torch.as_tensor(theta, dtype=torch.float32, device=self.device)

    def reset(self, theta: torch.Tensor) -> None:
        self.theta = theta
        self.t = 0

    def expected_reward(self, actions: torch.Tensor) -> torch.Tensor:
        """theta[i, actions[i]]: the expected payout of each game's pull."""
        return self.theta.gather(1, actions[:, None]).squeeze(1)

    def step(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """(obs, reward, done) for every game; obs and reward are both the payout."""
        payout = torch.bernoulli(self.expected_reward(actions), generator=self.generator)
        self.t += 1
        return payout, payout, self.t == self.horizon

    def pseudo_regret(self, actions: torch.Tensor) -> torch.Tensor:
        """Expected regret of each game given its actions (n, T): sum_t max(theta) - theta[a_t]."""
        return (self.theta.max(1, keepdim=True).values - self.theta.gather(1, actions)).sum(1)
