"""Meta-training of the RL^2 network (l2e.rl2) with batched advantage actor-critic (A2C).

Every update plays `batch_size` games at once, each on a new theta drawn from the prior, so the
network cannot memorise which arm is better: it has to learn how to find out.

    uv run l2e-train                                    # GRU, H = 20
    uv run l2e-train model=lstm env.horizon=50 updates=10000

Writes model.pt (the checkpoint with the best validation regret) and train_log.csv (validation regret
of the greedy and the sampled policy, training time without validation) to the run
directory. Evaluate it like any agent: uv run l2e agent=rl2 agent.checkpoint=<run dir>/model.pt
"""

import csv
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import hydra
import numpy as np
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch import nn

from l2e.bandit import BatchedBandit
from l2e.evaluate import CONF, derive_seeds
from l2e.rl2 import RL2Net, build_net, save_model

log = logging.getLogger(__name__)


@dataclass
class Rollout:
    """One batch of games, every tensor of shape (n_games, horizon)."""

    actions: torch.Tensor
    rewards: torch.Tensor  # the training reward: theta[a] or the sampled payout
    log_probs: torch.Tensor
    entropy: torch.Tensor
    values: torch.Tensor


def rollout(net: RL2Net, env: BatchedBandit, theta, generator, greedy=False, expected_reward=True) -> Rollout:
    """Play one game per row of theta. The network always reads the sampled payouts."""
    env.reset(theta)
    horizon = env.horizon
    logits, value, state = net.start(len(theta))
    steps = []
    for t in range(horizon):
        log_p = torch.log_softmax(logits, dim=1)
        if greedy:
            action = logits.argmax(1)
        else:
            action = torch.multinomial(log_p.exp(), 1, generator=generator).squeeze(1)
        mean = env.expected_reward(action)
        _, payout, _ = env.step(action)
        entropy = -(log_p.exp() * log_p).sum(1)
        steps.append((action, mean if expected_reward else payout, log_p.gather(1, action[:, None]).squeeze(1), entropy, value))
        if t + 1 < horizon:
            logits, value, state = net.step(state, action, payout, t + 1, horizon)
    return Rollout(*(torch.stack(x, dim=1) for x in zip(*steps)))


def gae(rewards, values, gamma, lam):
    """Generalized advantage estimates (Schulman et al. 2016). The game ends at the horizon, so U = 0 after it."""
    advantages = torch.zeros_like(rewards)
    running = next_value = torch.zeros_like(rewards[:, 0])
    for t in reversed(range(rewards.shape[1])):
        delta = rewards[:, t] + gamma * next_value - values[:, t]
        running = delta + gamma * lam * running
        advantages[:, t] = running
        next_value = values[:, t]
    return advantages


def a2c_loss(batch: Rollout, gamma, lam, value_coef, entropy_coef):
    """Policy gradient with GAE advantages, value regression on the lambda-returns, entropy bonus.

    Rewards are divided by the horizon so returns lie in [0, 1] and value_coef does not depend on H.
    Advantages are normalized per batch, which makes the policy loss scale-free too.
    """
    rewards = batch.rewards / batch.rewards.shape[1]
    values = batch.values.detach()
    advantages = gae(rewards, values, gamma, lam)
    returns = advantages + values
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    policy_loss = -(advantages * batch.log_probs).mean()
    value_loss = (returns - batch.values).pow(2).mean()
    return policy_loss + value_coef * value_loss - entropy_coef * batch.entropy.mean()


def validate(net, bandit, theta, greedy, seed) -> float:
    """Mean pseudo-regret on the validation tasks. Payouts and sampled actions restart from `seed`,
    so every validation plays the same games (common random numbers)."""
    env = BatchedBandit.from_pomdp(bandit, theta.device, seed)
    generator = torch.Generator(theta.device).manual_seed(seed)
    with torch.no_grad():
        batch = rollout(net, env, theta, generator, greedy)
    return env.pseudo_regret(batch.actions).mean().item()


def pick_device(name: str) -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def train(cfg: DictConfig, out_dir: Path) -> list[dict]:
    """Train, save the best validation checkpoint to out_dir/model.pt, and return the log."""
    device = pick_device(cfg.device)
    cfg.env_seed, cfg.agent_seed, task_seed = derive_seeds(cfg.seed, 3)
    torch.manual_seed(cfg.agent_seed)

    bandit = instantiate(cfg.env)
    env = BatchedBandit.from_pomdp(bandit, device, cfg.env_seed)
    net = build_net(env.n_actions, cfg.model).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    generator = torch.Generator(device).manual_seed(cfg.agent_seed)
    task_rng = np.random.default_rng(task_seed)
    val_theta = env.sample_tasks(cfg.val_games, np.random.default_rng(cfg.val_task_seed))

    history, best, seconds = [], float("inf"), 0.0
    train_regret = float("nan")
    for update in range(cfg.updates + 1):
        if update % cfg.val_every == 0 or update == cfg.updates:
            val = {f"val_{mode}": validate(net, bandit, val_theta, mode == "greedy", cfg.val_task_seed)
                   for mode in ("greedy", "sampled")}
            val_regret = val["val_greedy" if cfg.greedy else "val_sampled"]
            row = {"update": update, "games": update * cfg.batch_size, "train_regret": train_regret,
                   **val, "val_regret": val_regret, "seconds": seconds}
            history.append(row)
            write_log(history, out_dir / "train_log.csv")
            if val_regret < best:
                best = val_regret
                save_model(net, out_dir / "model.pt", cfg.model, config=cfg, update=update, val_regret=val_regret)
            log.info(f"update {update:6d}  train regret {train_regret:.3f}  val regret {val_regret:.3f}  (best {best:.3f})")
        if update == cfg.updates:
            break

        start = time.perf_counter()
        entropy_coef = cfg.entropy_start + (cfg.entropy_end - cfg.entropy_start) * update / cfg.updates
        theta = env.sample_tasks(cfg.batch_size, task_rng)
        batch = rollout(net, env, theta, generator, expected_reward=cfg.expected_reward)
        loss = a2c_loss(batch, cfg.gamma, cfg.gae_lambda, cfg.value_coef, entropy_coef)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
        optimizer.step()
        train_regret = env.pseudo_regret(batch.actions).mean().item()  # .item() waits for the GPU
        seconds += time.perf_counter() - start
    return history


def write_log(history: list[dict], path: Path) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)


@hydra.main(version_base=None, config_path=str(CONF), config_name="train")
def main(cfg: DictConfig) -> None:
    out_dir = Path(HydraConfig.get().runtime.output_dir)
    train(cfg, out_dir)
    log.info(f"wrote {out_dir / 'model.pt'}")


if __name__ == "__main__":
    main()
