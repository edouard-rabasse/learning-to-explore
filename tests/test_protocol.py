import numpy as np
import torch
from omegaconf import OmegaConf

from l2e.agents import FixedActionAgent, UCB1Agent
from l2e.dp import BayesOptimalBanditAgent
from l2e.evaluate import CONF
from l2e.protocol import BayesQ, advantages, best_runs, counts_before, mean_ci, play_recorded, tasks
from l2e.rl2 import build_net, save_model

PRIOR = ([1.0, 1.0], [1.0, 1.0])


def test_counts_before_each_action():
    actions = np.array([[0, 1, 0]])
    payouts = np.array([[1, 0, 0]])
    counts = counts_before(actions, payouts, 2)
    np.testing.assert_array_equal(counts[0], [[0, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 1]])


def test_bayes_optimal_has_no_advantage_loss():
    theta = tasks(*PRIOR, 6, 300)
    actions, payouts = play_recorded(BayesOptimalBanditAgent(), *PRIOR, 6, theta, env_seed=1)
    q = BayesQ(*PRIOR, 6)(counts_before(actions, payouts, 2))
    assert np.allclose(advantages(q, actions), 0)


def test_advantages_sum_to_the_gap_to_bayes():
    """Performance difference lemma: E[sum_t A*] = V*(b0) - V(policy). Always pulling arm 0 earns
    H / 2 in expectation under a uniform prior."""
    horizon = 5
    theta = tasks(*PRIOR, horizon, 20000)
    actions, payouts = play_recorded(FixedActionAgent(0), *PRIOR, horizon, theta, env_seed=2)
    bayes_q = BayesQ(*PRIOR, horizon)
    gap, ci = mean_ci(advantages(bayes_q(counts_before(actions, payouts, 2)), actions).sum(1))
    assert abs(gap - (bayes_q.values[0][(0, 0, 0, 0)] - horizon / 2)) < max(3 * ci, 1e-3)


def test_play_recorded_matches_rewards():
    theta = tasks(*PRIOR, 8, 50)
    actions, payouts = play_recorded(UCB1Agent(c=0.2), *PRIOR, 8, theta, env_seed=3)
    assert actions.shape == payouts.shape == (50, 8)
    assert set(np.unique(payouts)) <= {0, 1}


def test_best_runs_picks_the_best_finished_config(tmp_path):
    model = OmegaConf.load(CONF / "model" / "gru.yaml")
    net = build_net(2, model)
    for name, updates, seed, val in [("a_s0", 10, 0, 1.0), ("a_s1", 10, 1, 1.2), ("b_s0", 20, 0, 0.9),
                                     ("b_s1", 20, 1, 1.0), ("c_s0", 30, 0, 0.1)]:
        run = tmp_path / name
        run.mkdir()
        last = updates if not name.startswith("c") else updates // 2  # c is still training
        (run / "train_log.csv").write_text(f"update,val_regret\n0,5.0\n{last},{val}\n")
        config = {"batch_size": 8, "updates": updates, "seed": seed, "expected_reward": False}
        save_model(net, run / "model.pt", model, config=config, update=last, val_regret=val)
    assert [p.parent.name for p in best_runs(tmp_path)] == ["b_s0", "b_s1"]
    assert torch.load(best_runs(tmp_path)[0], weights_only=True)["config"]["updates"] == 20
