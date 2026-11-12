import numpy as np
from omegaconf import OmegaConf

from l2e.report import aggregate, load_runs, main


def fake_run(root, agent, horizon, seed, reward):
    run = root / f"agent={agent},env.horizon={horizon},seed={seed}"
    (run / ".hydra").mkdir(parents=True)
    OmegaConf.save({"hydra": {"runtime": {"choices": {"agent": agent}}}}, run / ".hydra/hydra.yaml")
    OmegaConf.save([f"agent={agent}", f"env.horizon={horizon}", f"seed={seed}", "n_episodes=4"],
                   run / ".hydra/overrides.yaml")
    np.savez(run / "results.npz", rewards=np.full((4, horizon), reward))


def test_report(tmp_path):
    for horizon in (5, 10):
        for seed in (0, 1):
            fake_run(tmp_path, "oracle", horizon, seed, 1.0)
            fake_run(tmp_path, "ucb1", horizon, seed, 0.75)

    results = aggregate(load_runs(tmp_path), "oracle")
    assert list(results) == [(("env.horizon", "5"),), (("env.horizon", "10"),)]  # seeds pooled, numeric order
    ucb = results[(("env.horizon", "10"),)]["ucb1"]
    assert ucb.rewards.shape == (8, 10)
    assert np.allclose(ucb.regret.sum(axis=1), 2.5)

    main([str(tmp_path)])
    out = tmp_path / "report"
    for name in ("results.md", "results.tex", "cumulative.pdf", "sweep.pdf"):
        assert (out / name).exists()
