import numpy as np
import pytest

from l2e.bandit import BernoulliBandit
from l2e.dp import BanditBeliefMDP, BayesOptimalBanditAgent, backward_induction
from l2e.evaluate import evaluate


def brute_force_value(alphas, betas, steps):
    """Expectimax over all pull/payout sequences, directly on the Beta parameters."""
    if steps == 0:
        return 0.0
    best = -np.inf
    for a in range(len(alphas)):
        p = alphas[a] / (alphas[a] + betas[a])
        win, loss = list(alphas), list(betas)
        win[a] += 1
        loss[a] += 1
        value = p * (1 + brute_force_value(win, betas, steps - 1)) + (1 - p) * brute_force_value(alphas, loss, steps - 1)
        best = max(best, value)
    return best


def solve(**kwargs):
    return backward_induction(BanditBeliefMDP(BernoulliBandit(**kwargs)))


def test_state_count():
    # count vectors (w0, l0, w1, l1) summing to t, for t = 0..20: C(24, 4)
    assert solve(horizon=20).n_states == 10_626


def test_two_step_value():
    # pull once (0.5), then the best posterior mean: 2/3 after a win, 1/2 after a loss
    assert solve(horizon=2).values[0][(0, 0, 0, 0)] == pytest.approx(0.5 + 7 / 12)


@pytest.mark.parametrize("horizon", [1, 3, 5])
def test_matches_brute_force(horizon):
    alphas, betas = [2.0, 1.0, 1.0], [1.0, 1.0, 3.0]
    solution = solve(alphas=alphas, betas=betas, horizon=horizon)
    assert solution.values[0][(0,) * 6] == pytest.approx(brute_force_value(alphas, betas, horizon))


def test_simulated_return_matches_value():
    bandit = BernoulliBandit(horizon=10, seed=0)
    rng = np.random.default_rng(0)
    states = [bandit.sample_initial_state(rng) for _ in range(20_000)]
    agent = BayesOptimalBanditAgent()
    totals = evaluate(agent, bandit, states).sum(axis=1)
    value = agent.solution.values[0][agent.mdp.initial_state]
    assert abs(totals.mean() - value) < 4 * totals.std() / np.sqrt(len(totals))
