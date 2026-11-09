import numpy as np

from l2e.agents import UCB1Agent
from l2e.bandit import BernoulliBandit
from l2e.evaluate import evaluate


def test_ucb1_counts_track_observations():
    agent = UCB1Agent()
    agent.reset(BernoulliBandit(alphas=[2, 1], betas=[1, 3]))
    agent.update(0, 1, 1)
    agent.update(1, 0, 0)
    assert agent.alpha.tolist() == [3, 1] and agent.beta.tolist() == [1, 4]


def test_ucb1_without_bonus_is_greedy():
    agent = UCB1Agent(c=0.0)
    agent.reset(BernoulliBandit(alphas=[1, 3], betas=[1, 1]))
    assert agent.act() == 1


def test_ucb1_explores_less_pulled_arm():
    agent = UCB1Agent(c=10.0)
    agent.reset(BernoulliBandit(alphas=[30, 1], betas=[20, 1]))
    assert agent.act() == 1


def test_ucb1_finds_best_arm():
    bandit = BernoulliBandit(horizon=200, seed=0)
    rewards = evaluate(UCB1Agent(), bandit, [np.array([0.2, 0.8])] * 50)
    assert rewards[:, -50:].mean() > 0.7
