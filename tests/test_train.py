import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir

from l2e.bandit import BatchedBandit, BernoulliBandit
from l2e.evaluate import CONF, play
from l2e.rl2 import RL2Agent, build_net, load_model
from l2e.train import gae, rollout, train


def train_cfg(*overrides):
    with initialize_config_dir(config_dir=str(CONF), version_base=None):
        return compose("train", overrides=["device=cpu", *overrides])


def test_gae_lambda_one_is_reward_to_go_minus_value():
    rewards = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
    values = torch.tensor([[0.5, 0.2, 0.9], [0.1, 0.3, 0.4]])
    to_go = rewards.flip(1).cumsum(1).flip(1)
    torch.testing.assert_close(gae(rewards, values, 1.0, 1.0), to_go - values)


def test_gae_lambda_zero_is_td_error():
    rewards = torch.tensor([[1.0, 0.0, 1.0]])
    values = torch.tensor([[0.5, 0.2, 0.9]])
    next_values = torch.tensor([[0.2, 0.9, 0.0]])
    torch.testing.assert_close(gae(rewards, values, 0.9, 0.0), rewards + 0.9 * next_values - values)


@pytest.mark.parametrize("expected_reward", [True, False])
def test_rollout_rewards(expected_reward):
    env = BatchedBandit(alphas=[1, 1], betas=[1, 1], horizon=5, seed=0)
    theta = torch.tensor([[0.3, 0.8], [0.6, 0.1]])
    net = build_net(2, train_cfg().model)
    with torch.no_grad():
        batch = rollout(net, env, theta, torch.Generator().manual_seed(0), expected_reward=expected_reward)
    assert batch.actions.shape == batch.rewards.shape == batch.values.shape == (2, 5)
    if expected_reward:
        torch.testing.assert_close(batch.rewards, theta.gather(1, batch.actions))
    else:
        assert set(batch.rewards.unique().tolist()) <= {0.0, 1.0}


def test_train_writes_a_playable_checkpoint(tmp_path):
    cfg = train_cfg("updates=4", "val_every=2", "batch_size=8", "val_games=16", "env.horizon=5", "model.hidden_size=8")
    history = train(cfg, tmp_path)
    assert [row["update"] for row in history] == [0, 2, 4]
    assert (tmp_path / "train_log.csv").exists()

    _, checkpoint = load_model(tmp_path / "model.pt")
    assert checkpoint["val_regret"] == min(row["val_regret"] for row in history)
    assert checkpoint["config"]["env"]["horizon"] == 5

    agent = RL2Agent(tmp_path / "model.pt", seed=0)
    rewards = play(agent, BernoulliBandit(horizon=5, seed=0), np.array([0.2, 0.9]))
    assert rewards.shape == (5,)


def test_train_is_reproducible(tmp_path):
    cfg = train_cfg("updates=3", "val_every=3", "batch_size=8", "val_games=16", "env.horizon=4", "model.hidden_size=8")
    regrets = []
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        regrets.append([(row["train_regret"], row["val_regret"]) for row in train(cfg, tmp_path / name)])
    np.testing.assert_equal(*regrets)


def test_training_beats_untrained(tmp_path):
    """A short run on an easy prior (one arm is good on average) must clearly improve. Measured on the
    sampled policy: an untrained greedy policy that always pulls the good arm by luck already does well."""
    cfg = train_cfg("updates=150", "val_every=150", "batch_size=256", "val_games=2000",
                    "env.horizon=10", "env.alphas=[1,4]", "env.betas=[4,1]")
    history = train(cfg, tmp_path)
    assert history[-1]["val_sampled"] < 0.6 * history[0]["val_sampled"]
