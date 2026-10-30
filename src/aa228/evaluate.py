import numpy as np

from aa228.agents import Agent, FixedActionAgent, RandomAgent
from aa228.bandit import BernoulliBandit
from aa228.pomdp import POMDP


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


def main() -> None:
    bandit = BernoulliBandit(horizon=20, seed=0)
    thetas = np.stack([bandit.sample_initial_state() for _ in range(10_000)])
    agents = {"fixed arm 0": FixedActionAgent(0), "random": RandomAgent(seed=0)}

    oracle = thetas.max(axis=1).mean() * bandit.horizon
    print(f"{'oracle (knows theta)':<22}{oracle:6.2f}")
    for name, agent in agents.items():
        totals = evaluate(agent, bandit, thetas).sum(axis=1)
        stderr = totals.std() / np.sqrt(len(totals))
        print(f"{name:<22}{totals.mean():6.2f} ± {stderr:.2f}")
