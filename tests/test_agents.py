import numpy as np

from l2e.agents import UCB1Agent, EpsilonGreedyAgent, ThompsonSamplingAgent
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


def test_epsilon_greedy_counts_track_observations():
    agent = EpsilonGreedyAgent()
    agent.reset(BernoulliBandit(alphas=[2, 1], betas=[1, 3]))
    agent.update(0, 1, 1)
    agent.update(1, 0, 0)
    assert agent.alpha.tolist() == [3, 1] and agent.beta.tolist() == [1, 4]


def test_epsilon_greedy_without_eps_is_greedy():
    agent = EpsilonGreedyAgent(epsilon=0.0)
    bandit = BernoulliBandit(alphas=[1, 3], betas=[1, 1])
    bandit.reset([0.2,0.8])
    agent.reset(bandit)
    assert agent.act() == 1


def test_epsilon_greedy_with_full_decay_is_greedy():
    bandit = BernoulliBandit(alphas=[1, 3], betas=[1, 1], horizon=2, seed=0)
    rewards = evaluate(EpsilonGreedyAgent(epsilon=1.0, decay=0.0, seed = 1), bandit, [np.array([0.2, 0.8])] * 200)
    assert (0.55 > rewards[:, 0].mean() > 0.45) and (rewards[:, 1].mean() > 0.75)


def test_epsilon_greedy_with_max_eps_is_random():
    bandit = BernoulliBandit(horizon=200, seed=0)
    rewards = evaluate(EpsilonGreedyAgent(epsilon=1.0, decay=1.0, seed = 1), bandit, [np.array([0.2, 0.8])] * 50)
    assert 0.55 > rewards[:, -50:].mean() > 0.45


def test_epsilon_greedy_finds_best_arm():
    bandit = BernoulliBandit(horizon=200, seed=0)
    rewards = evaluate(EpsilonGreedyAgent(epsilon=0.1, decay=1.0, seed = 1), bandit, [np.array([0.2, 0.8])] * 50)
    assert rewards[:, -50:].mean() > 0.7


def test_thompson_sampling_counts_track_observations():
    agent = ThompsonSamplingAgent()
    agent.reset(BernoulliBandit(alphas=[2, 1], betas=[1, 3]))
    agent.update(0, 1, 1)
    agent.update(1, 0, 0)
    assert agent.alpha.tolist() == [3, 1] and agent.beta.tolist() == [1, 4]


def test_thompson_sampling_follows_confident_posterior():
    agent = ThompsonSamplingAgent(seed=1)
    agent.reset(BernoulliBandit(alphas=[1000, 1], betas=[1, 1000]))
    assert agent.act() == 0


def test_thompson_sampling_finds_best_arm():
    bandit = BernoulliBandit(horizon=200, seed=0)
    rewards = evaluate(ThompsonSamplingAgent(seed = 1), bandit, [np.array([0.2, 0.8])] * 50)
    assert rewards[:, -50:].mean() > 0.75
