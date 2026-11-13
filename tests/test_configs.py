import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from l2e.evaluate import CONF, evaluate, split_seeds


@pytest.mark.parametrize("agent", sorted(p.stem for p in (CONF / "agent").glob("*.yaml")))
@pytest.mark.parametrize("env", sorted(p.stem for p in (CONF / "env").glob("*.yaml")))
def test_config_runs(env, agent):
    with initialize_config_dir(config_dir=str(CONF), version_base=None):
        cfg = compose("evaluate", overrides=[f"env={env}", f"agent={agent}"])
    split_seeds(cfg)
    pomdp, agent = instantiate(cfg.env), instantiate(cfg.agent)
    states = [pomdp.sample_initial_state(np.random.default_rng(0)) for _ in range(2)]
    assert evaluate(agent, pomdp, states).shape == (2, pomdp.horizon)


def test_split_seeds_independent():
    """Regression test for issue #3: env and agent must not share the same RNG seed."""
    with initialize_config_dir(config_dir=str(CONF), version_base=None):
        cfg = compose("evaluate")
    split_seeds(cfg)
    assert cfg.env_seed != cfg.agent_seed
    assert cfg.env_seed != cfg.seed and cfg.agent_seed != cfg.seed
