import numpy as np

from aa228.agents import FixedActionAgent
from aa228.bandit import BernoulliBandit
from aa228.evaluate import evaluate
from aa228.pomdp import POMDP


def test_episode_lasts_horizon():
    bandit = BernoulliBandit(horizon=7, seed=0)
    states = [bandit.sample_initial_state() for _ in range(3)]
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
