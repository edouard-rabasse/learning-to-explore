import logging
from pathlib import Path

import hydra
import numpy as np
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig

from l2e.agents import Agent
from l2e.pomdp import POMDP

log = logging.getLogger(__name__)
CONF = Path(__file__).parents[2] / "conf"


def play(agent: Agent, pomdp: POMDP, state) -> np.ndarray:
    """Play one episode from hidden state `state` and return the reward of each step."""
    pomdp.reset(state)
    agent.reset(pomdp)
    rewards = np.zeros(pomdp.horizon)
    done = False
    while not done:
        action = agent.act()
        obs, reward, done = pomdp.step(action)
        agent.update(action, obs, reward)
        rewards[pomdp.t - 1] = reward
    return rewards


def evaluate(agent: Agent, pomdp: POMDP, initial_states) -> np.ndarray:
    """Rewards of shape (n_episodes, horizon), one episode per initial state."""
    return np.stack([play(agent, pomdp, s) for s in initial_states])


def derive_seeds(seed: int) -> tuple[int, int]:
    """Derive independent (env_seed, agent_seed) from a master seed."""
    # Spawned children share the root entropy but differ by spawn_key, so their hashed states are independent
    env_ss, agent_ss = np.random.SeedSequence(seed).spawn(2)
    return int(env_ss.generate_state(1)[0]), int(agent_ss.generate_state(1)[0])


def split_seeds(cfg: DictConfig) -> None:
    """Fill cfg.env_seed and cfg.agent_seed from cfg.seed, using derive_seeds."""
    cfg.env_seed, cfg.agent_seed = derive_seeds(cfg.seed)


@hydra.main(version_base=None, config_path=str(CONF), config_name="evaluate")
def main(cfg: DictConfig) -> None:
    split_seeds(cfg)
    pomdp = instantiate(cfg.env)
    agent = instantiate(cfg.agent)
    task_rng = np.random.default_rng(cfg.task_seed)
    states = [pomdp.sample_initial_state(task_rng) for _ in range(cfg.n_episodes)]

    rewards = evaluate(agent, pomdp, states)
    totals = rewards.sum(axis=1)
    hydra_cfg = HydraConfig.get()
    stderr = totals.std() / np.sqrt(len(totals))
    log.info(f"{hydra_cfg.runtime.choices.agent}: {totals.mean():.2f} ± {stderr:.2f}")
    out = Path(hydra_cfg.runtime.output_dir) / "results.npz"
    np.savez(out, rewards=rewards, initial_states=np.asarray(states))


if __name__ == "__main__":
    main()
