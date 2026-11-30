"""Train the grid of RL2 runs of a study, several at once (the GPU is far from full with one run).

    uv run python scripts/rl2_sweep.py multirun/rl2_h20 --workers 5
    uv run python scripts/rl2_sweep.py multirun/rl2_h50 -- env.horizon=50   # extra l2e-train overrides

One directory per run, named after its overrides. Finished runs are skipped, so an interrupted
sweep resumes where it stopped. Then: scripts/rl2_study.py tests every run, plot_rl2_study.py plots.
"""

import argparse
import csv
import itertools
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

GRID = {"batch_size": [1024, 4096, 8192], "updates": [3000, 6000, 12000], "seed": [0, 1, 2]}
# Is training on the expected reward theta[a] rather than the payout worth it?
ABLATIONS = [{"batch_size": 1024, "updates": 6000, "seed": s, "expected_reward": False} for s in (0, 1, 2)]


def run_name(overrides: dict) -> str:
    short = {"batch_size": "b", "updates": "u", "seed": "s", "expected_reward": "exp"}
    return "_".join(f"{short.get(k, k)}{int(v) if isinstance(v, bool) else v}" for k, v in overrides.items())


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
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        return f"FAILED {run_dir.name}\n{result.stderr[-2000:]}"
    return f"done {run_dir.name}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=Path, help="directory of the study")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("extra", nargs="*", help="overrides passed to every run, after --")
    args = parser.parse_args()

    runs = [dict(zip(GRID, values)) for values in itertools.product(*GRID.values())] + ABLATIONS
    runs.sort(key=lambda o: -o["updates"] * (o["batch_size"] + 4096))  # longest first: rough cost of a run
    with ThreadPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(train, o, args.root, args.extra) for o in runs]
        for i, job in enumerate(as_completed(jobs), 1):
            print(f"[{i}/{len(runs)}] {job.result()}", flush=True)


if __name__ == "__main__":
    main()
