import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from l2e.bandit import BatchedBandit, BernoulliBandit
from l2e.evaluate import CONF, evaluate, play
from l2e.rl2 import RL2Agent, build_net, load_model, play_games, replay_games, save_model

MODELS = sorted(p.stem for p in (CONF / "model").glob("*.yaml"))


def model_cfg(name):
    return OmegaConf.load(CONF / "model" / f"{name}.yaml")


def saved_net(model, path, n_actions=2, **meta):
    torch.manual_seed(0)
    net = build_net(n_actions, model_cfg(model))
    save_model(net, path, model_cfg(model), **meta)
    return net


@pytest.mark.parametrize("model", MODELS)
def test_agent_matches_batched_net(model, tmp_path):
    """The agent, one game at a time, sees the same inputs as the batched training rollout."""
    horizon, n_games = 6, 4
    net = saved_net(model, tmp_path / "model.pt")
    gen = torch.Generator().manual_seed(1)
    actions = torch.randint(0, 2, (n_games, horizon), generator=gen)
    rewards = torch.randint(0, 2, (n_games, horizon), generator=gen).float()

    with torch.no_grad():
        logits, _, state = net.start(n_games)
        batched = [logits]
        for t in range(horizon):
            logits, _, state = net.step(state, actions[:, t], rewards[:, t], t + 1, horizon)
            batched.append(logits)
    batched = torch.stack(batched, dim=1)  # (n_games, horizon + 1, n_actions)

    agent = RL2Agent(tmp_path / "model.pt")
    for i in range(n_games):
        agent.reset(BernoulliBandit(horizon=horizon))
        single = [agent.logits[0]]
        for a, r in zip(actions[i].tolist(), rewards[i].tolist()):
            agent.update(a, r, r)
            single.append(agent.logits[0])
        torch.testing.assert_close(torch.stack(single), batched[i])


class RecordingAgent(RL2Agent):
    def act(self):
        self.seen.append(self.logits[0].clone())
        return super().act()


@pytest.mark.parametrize("model", MODELS)
def test_play_matches_batched_rollout(model, tmp_path):
    """End to end: evaluate.play on BernoulliBandit vs a greedy rollout on BatchedBandit.
    With theta in {0, 1} the payouts are deterministic, so both must see the same logits."""
    horizon = 6
    theta = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]])
    net = saved_net(model, tmp_path / "model.pt")

    env = BatchedBandit(alphas=[1, 1], betas=[1, 1], horizon=horizon, seed=0)
    env.reset(theta)
    with torch.no_grad():
        logits, _, state = net.start(len(theta))
        batched = []
        for t in range(horizon):
            batched.append(logits)
            action = logits.argmax(1)
            _, reward, _ = env.step(action)
            logits, _, state = net.step(state, action, reward, t + 1, horizon)
    batched = torch.stack(batched, dim=1)

    agent = RecordingAgent(tmp_path / "model.pt", greedy=True)
    for i, th in enumerate(theta.numpy()):
        agent.seen = []
        play(agent, BernoulliBandit(horizon=horizon, seed=0), th)
        torch.testing.assert_close(torch.stack(agent.seen), batched[i])


@pytest.mark.parametrize("model", MODELS)
def test_save_load_roundtrip(model, tmp_path):
    cfg = OmegaConf.create({"width": 8, "env": {"horizon": "${width}"}})
    net = saved_net(model, tmp_path / "model.pt", n_actions=3, horizon=6, env=cfg.env)
    loaded, checkpoint = load_model(tmp_path / "model.pt")
    assert type(loaded.core) is type(net.core)
    assert checkpoint["horizon"] == 6 and checkpoint["env"] == {"horizon": 8}
    for (k, a), (_, b) in zip(net.state_dict().items(), loaded.state_dict().items()):
        assert torch.equal(a, b), k


def test_save_rejects_numpy_metadata(tmp_path):
    with pytest.raises(Exception):
        saved_net("gru", tmp_path / "model.pt", best=np.float64(0.9))


def test_step_accepts_integer_rewards():
    net = build_net(2, model_cfg("gru"))
    with torch.no_grad():
        _, _, state = net.start(2)
        action = torch.tensor([0, 1])
        as_int = net.step(state, action, torch.tensor([1, 0]), 3, 6)[0]
        as_float = net.step(state, action, torch.tensor([1.0, 0.0]), 3, 6)[0]
    torch.testing.assert_close(as_int, as_float)


def test_greedy_agent_takes_argmax():
    agent = RL2Agent(greedy=True, seed=0)
    agent.reset(BernoulliBandit())
    agent.logits = torch.tensor([[0.0, 2.0]])
    assert agent.act() == 1


def test_agent_samples_from_policy():
    agent = RL2Agent(seed=0)
    agent.reset(BernoulliBandit())
    agent.logits = torch.tensor([[0.0, 2.0]])
    freq = sum(agent.act() for _ in range(5_000)) / 5_000
    assert abs(freq - torch.sigmoid(torch.tensor(2.0)).item()) < 0.02


def test_untrained_agent_is_reproducible():
    logits = []
    for _ in range(2):
        agent = RL2Agent(seed=3)
        agent.reset(BernoulliBandit())
        agent.update(1, 1, 1)
        logits.append(agent.logits)
    assert torch.equal(*logits)


def test_agent_rejects_wrong_number_of_actions(tmp_path):
    saved_net("gru", tmp_path / "model.pt", n_actions=3)
    with pytest.raises(ValueError):
        RL2Agent(tmp_path / "model.pt").reset(BernoulliBandit())


@pytest.mark.parametrize("model", MODELS)
def test_play_games_pairs_with_evaluate(model, tmp_path):
    """play_games with the uniforms of default_rng(env_seed) plays the games of `evaluate` on
    BernoulliBandit(seed=env_seed): same actions and payouts, so the agents' regrets pair."""
    horizon, env_seed = 8, 3
    net = saved_net(model, tmp_path / "model.pt")
    theta = np.random.default_rng(0).random((50, 2))
    games = play_games(net, theta, np.random.default_rng(env_seed).random((50, horizon)))
    rewards = evaluate(RL2Agent(tmp_path / "model.pt", greedy=True), BernoulliBandit(horizon=horizon, seed=env_seed), theta)
    np.testing.assert_array_equal(games.payouts, rewards)

    replayed = replay_games(net, games.actions, games.payouts)
    np.testing.assert_allclose(replayed.logits, games.logits)
    np.testing.assert_allclose(replayed.memory, games.memory)
