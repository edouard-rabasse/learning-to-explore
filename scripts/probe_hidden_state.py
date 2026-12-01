"""What the memory of RL2 encodes, compared with the belief of the Bayes-optimal agent (H = 20).

    uv run python scripts/probe_hidden_state.py --out final_submission/figures

RL2 (greedy, the 3 seeds of the config picked on validation) plays the test games. At every decision
we record its memory (the GRU state it acts from), and compute, from the counts of its own history,
the Bayes-optimal belief: the counts (w0, l0, w1, l1), the posterior means, and the gap between the
Bayes-optimal Q-values of the two arms.

1. Linear probes (least squares, split by game, test R^2). Every probe also sees the time t, and R^2
   is measured within time steps: the counts sum to t, so pooled over t, R^2 near 1 comes for free.
   Feature sets: the memory of RL2; the memory of an untrained network fed the same games (a random
   recurrent network already remembers its inputs, the "reservoir effect" of Mikulik et al. 2020);
   the last 3 transitions (a finite memory, which cannot hold the counts). The memories are whitened
   (all their principal components, scaled to unit variance): with raw features, even a small ridge hides
   what a network keeps in low-variance directions, and the untrained network keeps a lot there
   (R^2 of the counts 0.90 with raw features, 0.98 whitened).
2. Compression: the same probes from the first k principal components of each memory.
3. Exchangeability: the Bayes agent acts on the counts only, whatever their order. eta^2 is the share
   of the variance of the logit gap of RL2 (within a time step) explained by the counts.
4. Mistakes: the Bayes-optimal advantage A*(s, a) = max_b Q*(s, b) - Q*(s, a) of each action of RL2.
   Summed over a game, it is exactly its expected regret above Bayes-optimal (protocol.advantages),
   and it shows whether its mistakes are on near-ties, where they cost little.
Writes probe_results.csv, probe_r2.pdf/.png and probe_pca.pdf/.png.
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from l2e.evaluate import derive_seeds
from l2e.protocol import BayesQ, advantages, best_runs, counts_before, mean_ci, tasks, uniforms
from l2e.report import AGENTS, STYLE, save
from l2e.rl2 import build_net, load_model, play_games, replay_games

PRIOR = ([1.0, 1.0], [1.0, 1.0])
HORIZON = 20
TARGETS = {"counts": [0, 1, 2, 3], "posterior means": [4, 5], "Bayes Q-gap": [6]}
FEATURES = {"trained": r"RL$^2$ memory", "untrained": "untrained network, same games", "last3": "last 3 transitions"}
COLORS = {"trained": AGENTS["rl2"][1], "untrained": "#898781", "last3": "#52514e"}
PCS = [1, 2, 3, 4, 6, 8, 16, 64]
NEAR_TIE = 0.01


def last_transitions(actions, payouts, k) -> np.ndarray:
    """One-hot of the last k (action, payout) pairs before each decision, 'none' before the game."""
    n, horizon = actions.shape
    code = np.concatenate([np.full((n, k), 4), 2 * actions + payouts], axis=1)  # 4 = none
    lags = np.stack([code[:, k - j: k - j + horizon] for j in range(1, k + 1)], axis=-1)
    return np.eye(5)[lags].reshape(n, horizon, 5 * k)


def collect(checkpoint: Path, episodes, seed) -> dict:
    env_seed, agent_seed = derive_seeds(seed)
    theta = tasks(*PRIOR, HORIZON, episodes)
    net, meta = load_model(checkpoint)
    games = play_games(net, theta, uniforms(episodes, HORIZON, env_seed))
    torch.manual_seed(agent_seed)
    control = replay_games(build_net(net.n_actions, meta["model"]).eval(), games.actions, games.payouts)

    counts = counts_before(games.actions, games.payouts, 2)
    q = BayesQ(*PRIOR, HORIZON)(counts)
    alphas, betas = map(np.array, PRIOR)
    wins, losses = counts[..., 0::2], counts[..., 1::2]
    means = (alphas + wins) / (alphas + betas + wins + losses)
    return {
        "trained": games.memory, "untrained": control.memory,
        "last3": last_transitions(games.actions, games.payouts, 3),
        "targets": np.concatenate([counts, means, (q[..., 0] - q[..., 1])[..., None]], axis=-1),
        "logit_gap": games.logits[..., 0] - games.logits[..., 1],
        "control_gap": control.logits[..., 0] - control.logits[..., 1],
        "counts": counts, "q": q, "actions": games.actions,
    }


def decisions(x: np.ndarray) -> np.ndarray:
    """(n, H, ...) -> (n * (H - 1), ...): the decisions t >= 1 (at t = 0 every game is the same)."""
    return x[:, 1:].reshape(-1, *x.shape[2:])


def within_r2(features, targets, time, test) -> np.ndarray:
    """Test R^2 of a linear probe from [features, one-hot(t)], within time steps."""
    x = np.concatenate([features, np.eye(HORIZON)[time]], axis=1)
    mean, sd = x[~test].mean(0), x[~test].std(0) + 1e-8
    x = (x - mean) / sd
    xtx = x[~test].T @ x[~test]
    w = np.linalg.solve(xtx + 1e-3 * np.trace(xtx) / len(xtx) * np.eye(len(xtx)), x[~test].T @ targets[~test])
    b = (targets[~test] - x[~test] @ w).mean(0)
    residual = targets[test] - x[test] @ w - b
    per_t = np.zeros((HORIZON, targets.shape[1]))
    for t in np.unique(time[test]):
        per_t[t] = targets[test][time[test] == t].mean(0)
    spread = targets[test] - per_t[time[test]]
    return 1 - (residual ** 2).sum(0) / (spread ** 2).sum(0)


def pcs(features, test, k) -> np.ndarray:
    centered = features - features[~test].mean(0)
    _, _, vt = np.linalg.svd(centered[~test][::10], full_matrices=False)
    return centered @ vt[:k].T


def eta2(values, groups, time) -> float:
    """Share of the within-time variance of `values` explained by the groups (exact counts)."""
    _, g = np.unique(groups, axis=0, return_inverse=True)
    _, tt = np.unique(time, return_inverse=True)
    def ss(labels):
        means = np.bincount(labels, values) / np.bincount(labels)
        return ((values - means[labels]) ** 2).sum()
    return 1 - ss(g) / ss(tt)


def analyse(data, test_share=0.2) -> dict:
    n, horizon = data["actions"].shape
    time = decisions(np.broadcast_to(np.arange(horizon), (n, horizon)))
    test = decisions(np.broadcast_to(np.arange(n)[:, None] >= (1 - test_share) * n, (n, horizon)))
    targets = decisions(data["targets"])
    row = {}
    for name in FEATURES:
        features = decisions(data[name])
        if name != "last3":  # one-hot, nothing to whiten
            features = pcs(features, test, features.shape[1])
        r2 = within_r2(features, targets, time, test)
        row.update({f"r2_{name}_{group}": float(r2[cols].mean()) for group, cols in TARGETS.items()})
    for name in ("trained", "untrained"):
        features = decisions(data[name])
        for k in PCS:
            r2 = within_r2(pcs(features, test, k), targets, time, test)
            row.update({f"pc{k}_{name}_{group}": float(r2[cols].mean()) for group, cols in TARGETS.items()})

    groups = np.concatenate([time[:, None], decisions(data["counts"])], axis=1)
    row["eta2_trained"] = eta2(decisions(data["logit_gap"]), groups, time)
    row["eta2_untrained"] = eta2(decisions(data["control_gap"]), groups, time)

    q, actions = data["q"], data["actions"]
    advantage = advantages(q, actions)
    dq = np.abs(q[..., 0] - q[..., 1])
    mistakes = advantage > 1e-9
    row["mistake_rate"] = float(mistakes.mean())
    row["non_tie_agreement"] = float(1 - mistakes[dq > 1e-9].mean())
    row["mistakes_near_tie"] = float((dq[mistakes] < NEAR_TIE).mean())
    row["loss_near_tie"] = float(advantage[dq < NEAR_TIE].sum() / advantage.sum())
    row["gap_to_bayes"], row["gap_to_bayes_ci"] = mean_ci(advantage.sum(1))
    return row


def mean_sd(rows, key) -> tuple[float, float]:
    x = [r[key] for r in rows]
    return float(np.mean(x)), float(np.std(x, ddof=1)) if len(x) > 1 else 0.0


def plot_r2(rows, width) -> plt.Figure:
    """Dot plot, not bars: the values are all between 0.6 and 1, so the axis does not start at 0."""
    fig, ax = plt.subplots(figsize=(width, 2.2))
    x = np.arange(len(TARGETS))
    for j, (name, label) in enumerate(FEATURES.items()):
        mean, sd = zip(*(mean_sd(rows, f"r2_{name}_{group}") for group in TARGETS))
        hollow = name == "last3"  # a light fill alone is too faint on white
        ax.errorbar(x + (j - 1) * 0.2, mean, yerr=sd, linestyle="none", marker="o", markersize=4,
                    color="#52514e" if hollow else COLORS[name], markerfacecolor="white" if hollow else COLORS[name],
                    markeredgecolor="#52514e" if hollow else "white", label=label)
    ax.set_xticks(x, list(TARGETS))
    ax.set_xlim(-0.5, len(TARGETS) - 0.5)
    ax.set_ylabel("Probe $R^2$ within time steps")
    ax.legend(loc="lower right", fontsize=6)
    return fig


def plot_pca(rows, width) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(width, 2.2))
    for name in ("trained", "untrained"):
        for group, style in (("posterior means", "-"), ("Bayes Q-gap", "--")):
            y = [mean_sd(rows, f"pc{k}_{name}_{group}")[0] for k in PCS]
            ax.plot(PCS, y, style, marker="o", markersize=3, color=COLORS[name], label=f"{FEATURES[name]}: {group}")
    ax.set_xscale("log")
    ax.set_xticks(PCS, [str(k) for k in PCS])
    ax.minorticks_off()
    ax.set_xlabel("Principal components of the memory")
    ax.set_ylabel("Probe $R^2$ within time steps")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right", fontsize=5.5)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--study", type=Path, default=Path("multirun/2026-11-22_rl2_h20"))
    parser.add_argument("--episodes", type=int, default=20000)
    parser.add_argument("--out", type=Path, default=Path("final_submission/figures"))
    parser.add_argument("--width", type=float, default=2.7)
    parser.add_argument("--replot", action="store_true", help="only redraw the figures from probe_results.csv")
    args = parser.parse_args()

    if args.replot:
        with (args.out / "probe_results.csv").open() as f:
            rows = [{k: v if k == "checkpoint" else float(v) for k, v in r.items()} for r in csv.DictReader(f)]
        plt.style.use(STYLE)
        save(plot_r2(rows, args.width), args.out / "probe_r2")
        save(plot_pca(rows, args.width), args.out / "probe_pca")
        return

    rows = []
    for seed, checkpoint in enumerate(best_runs(args.study)):
        rows.append({"checkpoint": str(checkpoint), **analyse(collect(checkpoint, args.episodes, seed))})
        r = rows[-1]
        print(f"{checkpoint.parent.name}: R2 within t (trained / untrained / last 3): "
              + "  ".join(f"{g} {r[f'r2_trained_{g}']:.3f} / {r[f'r2_untrained_{g}']:.3f} / {r[f'r2_last3_{g}']:.3f}"
                          for g in TARGETS))
        print(f"  eta2 {r['eta2_trained']:.3f} (untrained {r['eta2_untrained']:.3f}); mistakes {r['mistake_rate']:.2%} "
              f"of decisions, {r['mistakes_near_tie']:.0%} of them near-ties (|dQ| < {NEAR_TIE}), "
              f"{r['loss_near_tie']:.0%} of the loss; gap to Bayes {r['gap_to_bayes']:.4f} ± {r['gap_to_bayes_ci']:.4f}")

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "probe_results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plt.style.use(STYLE)
    save(plot_r2(rows, args.width), args.out / "probe_r2")
    save(plot_pca(rows, args.width), args.out / "probe_pca")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
