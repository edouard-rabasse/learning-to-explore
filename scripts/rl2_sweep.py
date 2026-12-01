"""Train a grid of RL2 runs, several at once (the GPU is far from full with one run).

    uv run python scripts/rl2_sweep.py multirun/rl2_h50 --batch-size 8192 --updates 6000 12000 -- env.horizon=50

Grid: batch size x updates x seed x expected reward, each a list. Overrides after -- are passed
to every run. One directory per run, named after its grid values. Finished runs are skipped, so
an interrupted sweep resumes where it stopped. Then: scripts/rl2_study.py tests every run,
plot_rl2_study.py plots.

The H = 20 study of 2026-11-22 is these two sweeps in the same directory:

    uv run python scripts/rl2_sweep.py <dir> --expected-reward true
    uv run python scripts/rl2_sweep.py <dir> --batch-size 1024 8192 --updates 6000 --expected-reward false
"""

import argparse
import csv
import itertools
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

SHORT = {"batch_size": "b", "updates": "u", "seed": "s", "expected_reward": "exp"}


def run_name(overrides: dict) -> str:
    return "_".join(f"{SHORT[k]}{int(v) if isinstance(v, bool) else v}" for k, v in overrides.items())


def finished(run_dir: Path, updates: int) -> bool:
    log = run_dir / "train_log.csv"
    if not log.exists():
        return False
    with log.open() as f:
        rows = list(csv.DictReader(f))
    return bool(rows) and int(rows[-1]["update"]) == updates


def train(overrides: dict, root: Path, extra: list[str]) -> str:
    run_dir = root / run_name(overrides)
    if finished(run_dir, overrides["updates"]):
        return f"skip {run_dir.name}"
    values = {k: str(v).lower() if isinstance(v, bool) else v for k, v in overrides.items()}
    cmd = ["uv", "run", "l2e-train", *(f"{k}={v}" for k, v in values.items()), *extra, f"hydra.run.dir={run_dir}"]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        return f"FAILED {run_dir.name}\n{result.stderr[-2000:]}"
    return f"done {run_dir.name}"


def boolean(v: str) -> bool:
    return {"true": True, "false": False}[v.lower()]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=Path, help="directory of the study")
    parser.add_argument("--batch-size", type=int, nargs="+", default=[1024, 4096, 8192])
    parser.add_argument("--updates", type=int, nargs="+", default=[3000, 6000, 12000])
    parser.add_argument("--seed", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--expected-reward", type=boolean, nargs="+", default=[False])
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("extra", nargs="*", help="overrides passed to every run, after --")
    args = parser.parse_args()

    grid = {k: getattr(args, k) for k in SHORT}
    runs = [dict(zip(grid, values)) for values in itertools.product(*grid.values())]
    runs.sort(key=lambda o: -o["updates"] * (o["batch_size"] + 4096))  # longest first: rough cost of a run
    with ThreadPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(train, o, args.root, args.extra) for o in runs]
        for i, job in enumerate(as_completed(jobs), 1):
            print(f"[{i}/{len(runs)}] {job.result()}", flush=True)


if __name__ == "__main__":
    main()
