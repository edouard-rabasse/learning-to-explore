"""RL^2 (Duan et al. 2016, Wang et al. 2016): a recurrent actor-critic whose memory is its belief.

At every step the network reads the last transition (action, reward) and the time. Trained on
many tasks drawn from the prior, it learns to explore and exploit from its memory alone.

The architecture is a swappable recurrent core: any module with `hidden_size`,
`initial_state(batch_size) -> state` and `forward(x, state) -> (features, state)`.
Add a class here and a YAML in conf/model/ to try another one.
"""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch import nn

from l2e.agents import Agent


class GRUCore(nn.Module):
    def __init__(self, input_size, hidden_size=64):
        super().__init__()
        self.hidden_size = hidden_size
        self.cell = nn.GRUCell(input_size, hidden_size)

    def initial_state(self, batch_size):
        return self.cell.weight_ih.new_zeros(batch_size, self.hidden_size)

    def forward(self, x, h):
        h = self.cell(x, h)
        return h, h


class LSTMCore(nn.Module):
    def __init__(self, input_size, hidden_size=64):
        super().__init__()
        self.hidden_size = hidden_size
        self.cell = nn.LSTMCell(input_size, hidden_size)

    def initial_state(self, batch_size):
        h = self.cell.weight_ih.new_zeros(batch_size, self.hidden_size)
        return h, torch.zeros_like(h)

    def forward(self, x, state):
        h, c = self.cell(x, state)
        return h, (h, c)


class RL2Net(nn.Module):
    """Recurrent core with a policy head (logits) and a value head.

    Input at step t: [one-hot(a_{t-1}), r_{t-1}, t / horizon], all zeros at t = 0.
    """

    def __init__(self, n_actions, core):
        super().__init__()
        self.n_actions = n_actions
        self.core = core
        self.policy = nn.Linear(core.hidden_size, n_actions)
        self.value = nn.Linear(core.hidden_size, 1)

    @staticmethod
    def input_size(n_actions):
        return n_actions + 2

    def start(self, batch_size):
        """First step of a game, before any transition: (logits, value, state)."""
        x = self.policy.weight.new_zeros(batch_size, self.input_size(self.n_actions))
        return self._forward(x, self.core.initial_state(batch_size))

    def step(self, state, prev_action, prev_reward, t, horizon):
        """Read the transition (prev_action, prev_reward) that led to step t: (logits, value, state)."""
        prev_reward = prev_reward.float()
        time = torch.full_like(prev_reward, t / horizon)
        x = torch.cat([F.one_hot(prev_action, self.n_actions).float(), prev_reward[:, None], time[:, None]], dim=1)
        return self._forward(x, state)

    def _forward(self, x, state):
        features, state = self.core(x, state)
        return self.policy(features), self.value(features).squeeze(-1), state


def build_net(n_actions, model_cfg) -> RL2Net:
    """RL2Net around the core described by `model_cfg` (a conf/model/ config, with `_target_`)."""
    return RL2Net(n_actions, instantiate(model_cfg, input_size=RL2Net.input_size(n_actions)))


def plain(value):
    """A config as a plain dict, interpolations resolved: torch.load(weights_only=True) only reads plain types."""
    return OmegaConf.to_container(value, resolve=True) if OmegaConf.is_config(value) else value


def save_model(net: RL2Net, path, model_cfg, **meta) -> None:
    """Weights, what is needed to rebuild the network (core config, n_actions), and metadata."""
    meta = {k: plain(v) for k, v in meta.items()}
    OmegaConf.create(meta)  # fails now rather than at load time on types such as numpy scalars
    torch.save({"state_dict": net.state_dict(), "model": plain(model_cfg), "n_actions": net.n_actions, **meta}, path)


def load_model(path) -> tuple[RL2Net, dict]:
    """The network and the whole checkpoint dict (model config, n_actions and any saved metadata)."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    net = build_net(checkpoint["n_actions"], checkpoint["model"])
    net.load_state_dict(checkpoint["state_dict"])
    return net.eval(), checkpoint


class RL2Agent(Agent):
    """Plays an RL2Net. Its belief is the recurrent state, advanced by every transition in `update`.

    Without a checkpoint it plays an untrained GRU network (a reference, and for tests).
    """

    def __init__(self, checkpoint=None, greedy=False, seed=None):
        self.greedy = greedy
        self.rng = np.random.default_rng(seed)
        self.net = load_model(checkpoint)[0] if checkpoint else None

    def reset(self, pomdp):
        super().reset(pomdp)
        n_actions = len(pomdp.actions)
        if self.net is None:
            with torch.random.fork_rng():
                torch.manual_seed(int(self.rng.integers(2**31)))
                self.net = RL2Net(n_actions, GRUCore(RL2Net.input_size(n_actions))).eval()
        if self.net.n_actions != n_actions:
            raise ValueError(f"network trained for {self.net.n_actions} actions, environment has {n_actions}")
        self.t = 0
        with torch.no_grad():
            self.logits, _, self.state = self.net.start(1)

    def act(self):
        if self.greedy:
            return int(self.logits.argmax())
        probs = torch.softmax(self.logits[0].double(), dim=0).numpy()
        return int(self.rng.choice(len(probs), p=probs))

    def update(self, action, obs, reward):
        self.t += 1
        with torch.no_grad():
            self.logits, _, self.state = self.net.step(
                self.state, torch.tensor([action]), torch.tensor([float(reward)]), self.t, self.pomdp.horizon
            )


@dataclass
class Games:
    """A batch of games played by an RL2Net: arrays of shape (n_games, horizon, ...)."""

    actions: np.ndarray
    payouts: np.ndarray
    logits: np.ndarray  # policy logits read by each action
    memory: np.ndarray  # recurrent state read by each action


def memory(state) -> torch.Tensor:
    """The recurrent state as one vector per game: h for a GRU, (h, c) concatenated for an LSTM."""
    return torch.cat(state, dim=-1) if isinstance(state, tuple) else state


@torch.no_grad()
def unroll(net: RL2Net, n_games, horizon, choose) -> tuple[np.ndarray, np.ndarray]:
    """Logits and memory at every step; choose(t, logits) returns the step's (actions, payouts)."""
    logits, states = [], []
    out, _, state = net.start(n_games)
    for t in range(horizon):
        logits.append(out.numpy())
        states.append(memory(state).numpy())
        actions, payouts = choose(t, out)
        if t + 1 < horizon:
            out, _, state = net.step(state, torch.as_tensor(actions), torch.as_tensor(payouts), t + 1, horizon)
    return np.stack(logits, axis=1), np.stack(states, axis=1)


def play_games(net: RL2Net, theta: np.ndarray, uniforms: np.ndarray) -> Games:
    """Greedy games, all at once. Pulling arm a at step t pays 1 if uniforms[i, t] < theta[i, a]:
    with uniforms = default_rng(env_seed).random((n, H)), these are the games that `evaluate` plays
    on BernoulliBandit(seed=env_seed), so the results pair with every other agent's."""
    n, horizon = uniforms.shape
    actions, payouts = np.zeros((2, n, horizon), dtype=np.int64)

    def choose(t, logits):
        actions[:, t] = logits.argmax(1).numpy()
        payouts[:, t] = uniforms[:, t] < theta[np.arange(n), actions[:, t]]
        return actions[:, t], payouts[:, t]

    logits, states = unroll(net, n, horizon, choose)
    return Games(actions, payouts, logits, states)


def replay_games(net: RL2Net, actions: np.ndarray, payouts: np.ndarray) -> Games:
    """The logits and memory of `net` fed the given games, whatever it would have played."""
    logits, states = unroll(net, *actions.shape, lambda t, _: (actions[:, t], payouts[:, t]))
    return Games(actions, payouts, logits, states)
