"""Tables and figures from `l2e` runs: uv run l2e-report multirun/<dir>.

Every run directory below the root (with a `results.npz`) is one (agent, setting, seed).
The setting is the overrides that vary across runs, other than the agent and the seeds,
e.g. `env.horizon=20`. Runs that differ only by their seeds are pooled.
Regret is paired with the reference agent (the oracle) on the same tasks and seeds.
"""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
from omegaconf import OmegaConf

STYLE = Path(__file__).with_name("paper.mplstyle")
SEEDS = ("seed", "task_seed")
Z = 1.96  # 95% confidence intervals

# agent: (label, color, linestyle, marker). The learning agents take the categorical slots
# in order, the trivial baselines are grays so that the comparison of interest stands out.
AGENTS = {
    "bayes_optimal": ("Bayes-optimal", "#2a78d6", "-", "o"),
    "rl2": (r"RL$^2$", "#e34948", "-", "v"),
    "thompson_sampling": ("Thompson sampling", "#eb6834", "-", "s"),
    "ucb1": ("UCB1", "#1baf7a", "-", "^"),
    "epsilon_greedy": (r"$\epsilon$-greedy", "#eda100", "-", "D"),
    "random": ("Random", "#52514e", "--", None),
    "fixed": ("Fixed arm", "#898781", ":", None),
    "oracle": ("Oracle", "#0b0b0b", "-.", None),
}
EXTRA_COLORS = ["#e87ba4", "#008300", "#6250d6"]
EXTRA_MARKERS = ["P", "X", "*"]


@dataclass
class Run:
    agent: str  # agent config name, plus its swept parameters if any
    setting: tuple[tuple[str, str], ...]
    seeds: tuple[str, ...]
    rewards: np.ndarray  # (n_episodes, horizon)


@dataclass
class Result:
    rewards: np.ndarray
    regret: np.ndarray | None  # reference rewards minus rewards, same shape


def load_runs(root: Path) -> list[Run]:
    raw = []
    for path in sorted(root.rglob("results.npz")):
        hydra = path.parent / ".hydra"
        agent = OmegaConf.load(hydra / "hydra.yaml").hydra.runtime.choices.agent
        overrides = dict(str(o).split("=", 1) for o in OmegaConf.load(hydra / "overrides.yaml"))
        overrides.pop("agent", None)
        raw.append((agent, overrides, np.load(path)["rewards"]))

    keys = {k for _, o, _ in raw for k in o}
    varying = sorted(k for k in keys if len({o.get(k) for _, o, _ in raw}) > 1)
    runs = []
    for agent, o, rewards in raw:
        params = [f"{k.removeprefix('agent.')}={o[k]}" for k in varying if k.startswith("agent.") and k in o]
        setting = tuple((k, o.get(k, "")) for k in varying if not k.startswith("agent.") and k not in SEEDS)
        seeds = tuple(o.get(k, "") for k in SEEDS)
        name = f"{agent} ({', '.join(params)})" if params else agent
        runs.append(Run(name, setting, seeds, rewards))
    return runs


def aggregate(runs: list[Run], reference: str) -> dict[tuple, dict[str, Result]]:
    """{setting: {agent: Result}}, episodes pooled over seeds (see pool)."""
    refs = {(r.setting, r.seeds): r.rewards for r in runs if r.agent == reference}
    pooled = defaultdict(lambda: defaultdict(list))
    for r in runs:
        ref = refs.get((r.setting, r.seeds))
        pooled[r.setting][r.agent].append((r.rewards, None if ref is None else ref - r.rewards, r.seeds[-1]))

    results = {}
    for setting in sorted(pooled, key=sort_key):
        results[setting] = {}
        for agent in sorted(pooled[setting], key=agent_order):
            rewards, regrets, task_seeds = zip(*pooled[setting][agent])
            regret = None if any(g is None for g in regrets) else pool(regrets, task_seeds)
            results[setting][agent] = Result(pool(rewards, task_seeds), regret)
    return results


def pool(episodes, task_seeds) -> np.ndarray:
    """Runs with the same task_seed replay the same tasks: they are averaged task by task, as the
    replicates of a task are correlated, so that confidence intervals are over independent tasks."""
    groups = defaultdict(list)
    for x, task_seed in zip(episodes, task_seeds):
        groups[task_seed].append(x)
    return np.concatenate([np.mean(g, axis=0) for g in groups.values()])


def sort_key(setting):
    return tuple((k, float(v)) if is_number(v) else (k, v) for k, v in setting)


def is_number(v: str) -> bool:
    try:
        float(v)
        return True
    except ValueError:
        return False


def agent_order(agent: str):
    base = agent.split(" ")[0]
    return (list(AGENTS).index(base) if base in AGENTS else len(AGENTS), agent)


def agent_style(agent: str, unknown: list[str]) -> dict:
    if agent in AGENTS:
        label, color, ls, marker = AGENTS[agent]
    else:
        i = unknown.index(agent) % len(EXTRA_COLORS)
        label, color, ls, marker = agent.replace("_", " "), EXTRA_COLORS[i], "-", EXTRA_MARKERS[i]
    return dict(label=label, color=color, linestyle=ls, marker=marker)


def setting_label(setting) -> str:
    return ", ".join(f"{k.split('.')[-1]}={v}" for k, v in setting)


def mean_ci(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return x.mean(axis=0), Z * x.std(axis=0, ddof=1) / np.sqrt(len(x))


# ---------- tables ----------


def table_cells(results, reference):
    """Rows of formatted cells, a header per setting, and which cells are the best."""
    settings = list(results)
    agents = sorted({a for res in results.values() for a in res}, key=agent_order)
    columns = [(s, metric) for s in settings for metric in ("reward", "regret")
               if metric == "reward" or any(r.regret is not None for r in results[s].values())]

    stats = {}
    for s, metric in columns:
        for a, res in results[s].items():
            x = res.rewards if metric == "reward" else res.regret
            if x is not None:
                stats[a, s, metric] = mean_ci(x.sum(axis=1))
    best = {}
    for s, metric in columns:
        candidates = {a: stats[a, s, metric][0] for a in agents if (a, s, metric) in stats and a != reference}
        if candidates:
            pick = max if metric == "reward" else min
            best[s, metric] = pick(candidates, key=candidates.get)
    return agents, columns, stats, best


def markdown_table(results, reference) -> str:
    agents, columns, stats, best = table_cells(results, reference)
    head = ["Agent"] + [" ".join(filter(None, [setting_label(s), m])) for s, m in columns]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for a in agents:
        cells = []
        for s, m in columns:
            if (a, s, m) not in stats:
                cells.append("–")
                continue
            mean, ci = stats[a, s, m]
            cell = f"{mean:.2f} ± {ci:.2f}"
            cells.append(f"**{cell}**" if best.get((s, m)) == a else cell)
        lines.append(f"| {a} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def latex_table(results, reference) -> str:
    """booktabs table: one column group per setting, best non-reference agent in bold."""
    agents, columns, stats, best = table_cells(results, reference)
    unknown = unknown_agents(results)
    settings = list(dict.fromkeys(s for s, _ in columns))
    lines = [r"\begin{tabular}{l" + "c" * len(columns) + "}", r"\toprule"]
    if any(settings):
        groups, start = [], 2
        for s in settings:
            n = sum(1 for c in columns if c[0] == s)
            groups.append((rf"\multicolumn{{{n}}}{{c}}{{${latex_setting(s)}$}}", start, start + n - 1))
            start += n
        lines.append(" & " + " & ".join(g for g, _, _ in groups) + r" \\")
        lines.append(" ".join(rf"\cmidrule(lr){{{i}-{j}}}" for _, i, j in groups))
    lines.append("Agent & " + " & ".join(
        r"Reward $\uparrow$" if m == "reward" else r"Regret $\downarrow$" for _, m in columns) + r" \\")
    lines.append(r"\midrule")
    for a in agents:
        if a == reference:
            lines.append(r"\midrule")
        cells = []
        for s, m in columns:
            if (a, s, m) not in stats:
                cells.append("--")
                continue
            mean, ci = stats[a, s, m]
            num = rf"{mean:.2f}"
            cells.append((rf"$\mathbf{{{num}}}" if best.get((s, m)) == a else f"${num}") + rf"{{\scriptstyle \pm {ci:.2f}}}$")
        lines.append(f"{agent_style(a, unknown)['label']} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def latex_setting(setting) -> str:
    names = {"horizon": "H"}
    return ",\\ ".join(f"{names.get(k.split('.')[-1], k.split('.')[-1])}={v}" for k, v in setting)


# ---------- figures ----------


def plot_curves(results, reference, hide, width) -> plt.Figure:
    """Cumulative regret over time (cumulative reward if there is no reference), one panel per setting."""
    use_regret = all(r.regret is not None for res in results.values() for a, r in res.items() if a != reference)
    unknown = unknown_agents(results)
    n = len(results)
    ncols = min(n, 3)
    nrows = -(-n // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, 1.9 * nrows + 0.35), squeeze=False)
    for ax, (setting, res) in zip(axes.flat, results.items()):
        for agent, r in res.items():
            if agent in hide or (use_regret and agent == reference):
                continue
            x = r.regret if use_regret else r.rewards
            mean, ci = mean_ci(np.cumsum(x, axis=1))
            t = np.arange(1, len(mean) + 1)
            style = agent_style(agent, unknown)
            ax.plot(t, mean, markevery=max(1, len(t) // 6), **style)
            ax.fill_between(t, mean - ci, mean + ci, color=style["color"], alpha=0.15, linewidth=0)
        ax.set_xlabel("Step $t$")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.set_xlim(1, ax.get_xlim()[1])
        ax.set_ylim(bottom=0)
        if setting:
            ax.set_title(f"${latex_setting(setting)}$")
    for ax in axes[:, 0]:
        ax.set_ylabel("Cumulative regret" if use_regret else "Cumulative reward")
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    shared_legend(fig, axes.flat[0])
    return fig


def plot_sweep(results, reference, hide, width) -> plt.Figure | None:
    """Total regret (or reward) against the swept parameter, when a single numeric one is swept."""
    keys = {k for s in results for k, _ in s}
    if len(keys) != 1 or not all(is_number(v) for s in results for _, v in s):
        return None
    key = keys.pop()
    use_regret = all(r.regret is not None for res in results.values() for a, r in res.items() if a != reference)
    unknown = unknown_agents(results)
    curves = defaultdict(list)
    for setting, res in results.items():
        for agent, r in res.items():
            if agent not in hide and not (use_regret and agent == reference):
                x = r.regret if use_regret else r.rewards
                curves[agent].append((float(setting[0][1]), *mean_ci(x.sum(axis=1))))

    fig, ax = plt.subplots(figsize=(0.6 * width, 2.4))
    for agent in sorted(curves, key=agent_order):
        xs, means, cis = map(np.array, zip(*curves[agent]))
        ax.errorbar(xs, means, yerr=cis, markersize=4.5, **agent_style(agent, unknown))
    ticks = sorted({float(s[0][1]) for s in results})
    if ticks[0] > 0 and ticks[-1] / ticks[0] >= 4:
        ax.set_xscale("log")
        ax.minorticks_off()
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    name = key.split(".")[-1]
    ax.set_xlabel({"horizon": "Horizon $H$"}.get(name, name))
    ax.set_ylabel("Total regret" if use_regret else "Total reward")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", handlelength=1.8)
    return fig


def unknown_agents(results) -> list[str]:
    agents = sorted({a for res in results.values() for a in res}, key=agent_order)
    return [a for a in agents if a not in AGENTS]


def shared_legend(fig, ax):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=len(labels) if len(labels) <= 4 else 3)


def save(fig, path: Path):
    for ext in ("pdf", "png"):
        fig.savefig(path.with_suffix(f".{ext}"))
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=Path, help="multirun directory (or any directory of runs)")
    parser.add_argument("--out", type=Path, help="output directory, default: <root>/report")
    parser.add_argument("--reference", default="oracle", help="agent that regret is measured against")
    parser.add_argument("--hide", nargs="*", default=["random", "fixed"],
                        help="agents left out of the figures (still in the tables), `--hide` alone shows all")
    parser.add_argument("--width", type=float, default=5.5, help="figure width in inches (NeurIPS text width: 5.5)")
    args = parser.parse_args(argv)

    runs = load_runs(args.root)
    if not runs:
        raise SystemExit(f"no results.npz under {args.root}")
    results = aggregate(runs, args.reference)
    out = args.out or args.root / "report"
    out.mkdir(parents=True, exist_ok=True)

    table = markdown_table(results, args.reference)
    print(table)
    (out / "results.md").write_text(table + "\n")
    (out / "results.tex").write_text(latex_table(results, args.reference) + "\n")

    plt.style.use(STYLE)
    save(plot_curves(results, args.reference, args.hide, args.width), out / "cumulative")
    if (fig := plot_sweep(results, args.reference, args.hide, args.width)) is not None:
        save(fig, out / "sweep")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
