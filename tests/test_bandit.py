import numpy as np
import torch

from l2e.agents import FixedActionAgent
from l2e.bandit import BatchedBandit, BernoulliBandit
from l2e.evaluate import evaluate
from l2e.pomdp import POMDP


def test_episode_lasts_horizon():
    bandit = BernoulliBandit(horizon=7, seed=0)
    rng = np.random.default_rng(0)
    states = [bandit.sample_initial_state(rng) for _ in range(3)]
    assert evaluate(FixedActionAgent(0), bandit, states).shape == (3, 7)


def test_fixed_arm_reward_matches_theta():
    bandit = BernoulliBandit(seed=0)
    mean_reward = evaluate(FixedActionAgent(1), bandit, [np.array([0.3, 0.8])] * 5_000).mean()
    assert abs(mean_reward - 0.8) < 0.01


def test_explicit_model_matches_theta():
    bandit = BernoulliBandit(seed=0)
    s = np.array([0.3, 0.8])
    mean_obs = np.mean([POMDP.generate(bandit, s, 1)[1] for _ in range(5_000)])
    assert abs(mean_obs - 0.8) < 0.03
    assert bandit.reward(s, 1) == 0.8


def test_batched_tasks_match_bandit_tasks():
    bandit = BernoulliBandit(alphas=[2, 1], betas=[1, 3])
    rng = np.random.default_rng(0)
    expected = np.stack([bandit.sample_initial_state(rng) for _ in range(50)])
    theta = BatchedBandit.from_pomdp(bandit).sample_tasks(50, np.random.default_rng(0))
    np.testing.assert_allclose(theta.numpy(), expected, rtol=1e-6)


def test_batched_tasks_follow_prior():
    env = BatchedBandit(alphas=[2, 1], betas=[1, 3], horizon=5)
    theta = env.sample_tasks(20_000, np.random.default_rng(0))
    np.testing.assert_allclose(theta.mean(0).numpy(), [2 / 3, 1 / 4], atol=0.01)


def test_batched_payout_matches_theta():
    env = BatchedBandit(alphas=[1, 1], betas=[1, 1], horizon=5, seed=0)
    n = 20_000
    env.reset(torch.tensor([[0.3, 0.8]]).repeat(n, 1))
    obs, reward, _ = env.step(torch.zeros(n, dtype=torch.long))
    assert abs(reward.mean().item() - 0.3) < 0.01 and torch.equal(obs, reward)
    _, reward, _ = env.step(torch.ones(n, dtype=torch.long))
    assert abs(reward.mean().item() - 0.8) < 0.01


def test_batched_done_at_horizon():
    env = BatchedBandit(alphas=[1, 1], betas=[1, 1], horizon=4, seed=0)
    env.reset(env.sample_tasks(3, np.random.default_rng(0)))
    dones = [env.step(torch.zeros(3, dtype=torch.long))[2] for _ in range(4)]
    assert dones == [False, False, False, True]


def test_batched_seed_reproducible():
    theta = torch.full((100, 2), 0.5)
    payouts = []
    for _ in range(2):
        env = BatchedBandit(alphas=[1, 1], betas=[1, 1], horizon=5, seed=3)
        env.reset(theta)
        payouts.append(env.step(torch.zeros(100, dtype=torch.long))[1])
    assert torch.equal(*payouts)


def test_pseudo_regret():
    env = BatchedBandit(alphas=[1, 1], betas=[1, 1], horizon=3)
    env.reset(torch.tensor([[0.2, 0.7], [0.9, 0.4]]))
    best = torch.tensor([[1, 1, 1], [0, 0, 0]])
    torch.testing.assert_close(env.pseudo_regret(best), torch.zeros(2))
    torch.testing.assert_close(env.pseudo_regret(1 - best), torch.tensor([1.5, 1.5]))
