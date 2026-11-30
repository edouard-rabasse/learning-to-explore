# AA228 Final Project

Final project for AA228: Decision Making under Uncertainty.

The Python environment is managed with [uv](https://docs.astral.sh/uv/).

## 1. Install uv

macOS / Linux:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

or with Homebrew on macOS:

```bash
brew install uv
```

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Check that it worked:

```bash
uv --version
```

## 2. Set up the environment

From the repo root:

```bash
uv sync
```

This creates `.venv/` with the Python version in `.python-version` (uv downloads that Python if you don't have it) and installs the exact package versions from `uv.lock`. Run `uv sync` again whenever you pull changes to `pyproject.toml` or `uv.lock`.

## 3. Run code

**With `uv run`** (no activation needed, and it syncs the environment first if `pyproject.toml` or `uv.lock` changed):

```bash
uv run l2e                       # evaluate an agent (src/l2e/evaluate.py:main), see "Experiments" below
uv run python path/to/script.py
uv run pytest                    # run the tests
```

**The traditional way**, activating the virtual environment once per terminal:

```bash
source .venv/bin/activate        # Windows: .venv\Scripts\activate
l2e agent=oracle                 # same as: python -m l2e.evaluate agent=oracle
python path/to/script.py
pytest
deactivate                       # leave the environment
```

After activation, `python` is the project's Python with all dependencies, and `l2e` is importable from anywhere (the project is installed in editable mode, so code changes apply immediately). Unlike `uv run`, it does not sync for you: run `uv sync` after pulling dependency changes.

To use the environment in VS Code (including notebooks), select `.venv/bin/python` as the interpreter: `Cmd+Shift+P`, then "Python: Select Interpreter".

## 4. Add or remove packages

```bash
uv add numpy                 # add a dependency
uv add "torch>=2.4"          # add with a version constraint
uv add --dev pytest ruff     # add a dev-only dependency
uv remove numpy              # remove a dependency
```

`uv add` updates `pyproject.toml` and `uv.lock` and installs the package into `.venv/`. **Commit both `pyproject.toml` and `uv.lock`** so everyone stays on the same versions. Don't use `pip install`: it won't be recorded and others won't get the package.

Other useful commands:

```bash
uv lock --upgrade            # upgrade all locked versions
uv lock --upgrade-package numpy
uv tree                      # show the dependency tree
```

## Project layout

```
src/l2e/
  pomdp.py          # POMDP base class: model (S, A, O, T, R, Z, gamma, b0) + simulator
  bandit.py         # Bernoulli bandit with Beta priors, as a POMDP
  agents.py         # Agent interface (policy over beliefs) and agents
  dp.py             # finite-horizon MDP, backward induction, Bayes-optimal bandit agent
  rl2.py            # RL2 network (swappable GRU/LSTM core), checkpoints, and the RL2 agent
  train.py          # meta-training of RL2 with batched A2C (l2e-train)
  evaluate.py       # play episodes, evaluate an agent (Hydra entry point)
  report.py         # tables and figures from a directory of runs (l2e-report)
  paper.mplstyle    # matplotlib style for paper figures
conf/               # Hydra configs
  evaluate.yaml     # top-level config: defaults, number of episodes, seeds
  baselines.yaml    # sweep over all baseline agents
  train.yaml        # RL2 training: A2C hyperparameters, validation, seeds
  env/              # one YAML per environment
  agent/            # one YAML per agent
  model/            # one YAML per recurrent core of the RL2 network
scripts/            # standalone scripts, e.g. grid_search.py (tune the baselines' hyperparameters)
tests/              # pytest tests
outputs/, multirun/ # Hydra run outputs (not committed)
pyproject.toml      # project metadata and dependencies
uv.lock             # locked dependency versions (commit this)
```

## How the code fits together

Two interfaces, and one loop that connects them:

- **`POMDP`** ([pomdp.py](src/l2e/pomdp.py)) is the problem. It holds the full model (states, actions, observations, `transition` T, `observation` Z, `reward` R, `discount`, `horizon`, and `sample_initial_state` for the initial belief b0) and a simulator (`reset(state)`, then `step(action) -> (obs, reward, done)`).
- **`Agent`** ([agents.py](src/l2e/agents.py)) is a policy. `reset(pomdp)` starts a new episode and gives the agent the model, `act()` picks an action from the agent's belief (or history), and `update(action, obs, reward)` updates that belief.
- **`play` / `evaluate`** ([evaluate.py](src/l2e/evaluate.py)) run the loop below for any agent and any POMDP:

```
pomdp.reset(s0); agent.reset(pomdp)
repeat until done:
    a = agent.act()
    obs, r, done = pomdp.step(a)
    agent.update(a, obs, r)
```

For the bandit, the hidden state is `theta` (the payout probability of each arm), drawn from the Beta priors, so b0 is the prior and a meta-RL "task" is just an initial state. The observation is the payout, 0 or 1. All agents are evaluated on the same list of initial states so their scores are directly comparable.

### Experiments (Hydra)

Agents and environments are picked by config, with [Hydra](https://hydra.cc). Each YAML in `conf/agent/` and `conf/env/` names a class with `_target_` and lists its constructor arguments; Hydra builds the object. Any value can be overridden from the command line:

```bash
uv run l2e                                   # defaults: env=bandit, agent=random
uv run l2e agent=oracle env.horizon=40       # pick an agent, change a parameter
uv run l2e 'env.alphas=[5,1]' 'env.betas=[1,1]'  # asymmetric priors (quote lists in zsh)
uv run l2e -m agent=fixed,random,oracle env.horizon=10,20 seed=0,1,2  # sweep: all combinations
uv run l2e --cfg job                         # print the composed config without running
```

Each run writes to its own directory: `outputs/<date>_<agent>/` for a single run, `multirun/<date>/<overrides>/` for a sweep. It contains `results.npz` (the reward of every step of every episode, and the initial states), the log, and `.hydra/config.yaml` with the exact config used, so any result can be rerun.

There are two seeds. `task_seed` draws the initial states (the `theta`s): keep it fixed when comparing agents, so they all play the same tasks. `seed` drives everything else (the simulator and the agents): vary it to get error bars. It is a master seed: `split_seeds` in `evaluate.py` derives two independent seeds from it with `np.random.SeedSequence(seed).spawn(2)`, `env_seed` for the simulator and `agent_seed` for the agent, so the payouts and the agent's random choices are not correlated. Both are filled in at runtime (they are `???` in `evaluate.yaml`), so don't set them by hand: override `seed` instead.

### Baselines, tables and figures

```bash
uv run l2e --config-name baselines -m                              # every baseline, same tasks
uv run l2e --config-name baselines -m env.horizon=10,20,50 seed=0,1,2  # combined with other sweeps
uv run l2e-report multirun/<date>_baselines                        # tables + figures in <dir>/report/
```

`conf/baselines.yaml` is `evaluate.yaml` plus the list of agents to sweep (add new agents there). `l2e-report` reads every `results.npz` under the directory, groups the runs by the overrides that vary (other than the agent and the seeds), and pools the seeds. Regret is paired with the oracle run on the same tasks and seeds, so its confidence intervals are much tighter than the reward's. It writes:

- `results.md` (also printed) and `results.tex` (booktabs, best agent in bold): total reward and regret, mean ± 95% CI.
- `cumulative.pdf/.png`: cumulative regret over time, one panel per setting.
- `sweep.pdf/.png`: total regret against the swept parameter, when a single numeric one varies (e.g. the horizon).

Random and fixed are left out of the figures by default (they squash the y-axis); `--hide` alone shows every agent, `--hide ucb1` hides others. `--width` sets the figure width in inches (5.5 = NeurIPS text width). The figures use `paper.mplstyle` (Times, thin axes, embedded fonts) and fixed colors per agent: add a new agent to `AGENTS` in `report.py` to give it a label and a color, otherwise it gets the next free color.

### Adding an agent

Subclass `Agent`, keep its belief as attributes, and add a YAML in `conf/agent/`. Nothing else changes, and `tests/test_configs.py` automatically checks that every agent config runs on every environment. For example, a greedy agent whose belief is the win and loss counts:

```python
class GreedyAgent(Agent):
    def reset(self, pomdp):
        super().reset(pomdp)  # keeps self.pomdp
        self.wins = np.zeros(len(pomdp.actions))
        self.losses = np.zeros(len(pomdp.actions))

    def act(self):
        alpha = self.pomdp.alphas + self.wins
        beta = self.pomdp.betas + self.losses
        return int(np.argmax(alpha / (alpha + beta)))  # posterior mean payout

    def update(self, action, obs, reward):
        self.wins[action] += obs
        self.losses[action] += 1 - obs
```

with `conf/agent/greedy.yaml`:

```yaml
_target_: l2e.agents.GreedyAgent
```

Then `uv run l2e agent=greedy`. If the agent has parameters, list them in the YAML (an agent that uses randomness should take `seed: ${agent_seed}`, like `random.yaml`).

An agent that only uses `pomdp.actions` works on any POMDP. One that reads `pomdp.alphas` is bandit-specific, which is fine for bandit baselines.

### Adding an environment

Subclass `POMDP`, and add a YAML in `conf/env/` (see `bandit.yaml`, with `seed: ${env_seed}`). Set `states` (or `None` if continuous), `actions`, `observations`, `horizon`, and implement `sample_initial_state(rng)`, `transition`, `observation` and `reward`. `sample_initial_state` must use the `rng` it is given, not `self.rng`, so the tasks only depend on `task_seed`. The default `generate(s, a)` samples from these explicit models. Override it when sampling directly is faster, or when the received reward is random rather than its expectation (the bandit does both). Override `is_terminal` if episodes can end before the horizon.

### Planned pieces and where they go

- **Baselines (done):** random, fixed arm, epsilon-greedy, UCB1, Thompson sampling and the oracle in `agents.py`, run all at once with `conf/baselines.yaml`.
- **Exact Bayes-optimal policy (done, `agent=bayes_optimal`):** in `dp.py`. `BanditBeliefMDP` is the belief MDP of the bandit (state = counts `(w0, l0, w1, l1)`, win probability = posterior mean), `backward_induction` solves any finite-horizon `MDP` over its reachable states, and `BayesOptimalBanditAgent` solves once, tracks its counts in `update` and looks up its action in `act`. It plays in the regular `BernoulliBandit`, so it is evaluated on the same `theta`s as everyone else. The solve takes 0.02 s for H = 20 (10,626 states), 0.7 s for H = 50, 12 s for H = 100 (4.6M states).
- **RL² agent (done, `agent=rl2`):** see "Training RL²" below.
- **Another environment, e.g. exploring a room:** in its own file. Two things will need to change. `reset` should return an initial observation (the starting position). And `evaluate` needs a "trial" of several episodes in the same task, where the agent's memory is reset per task, not per episode.

### Training RL²

```bash
uv run l2e-train                                   # GRU, H = 20: ~3 min on a Mac GPU (mps), ~8 min on CPU
uv run l2e-train model=lstm env.horizon=50 updates=10000
uv run l2e agent=rl2 agent.checkpoint=outputs/train/<run>/model.pt agent.greedy=true   # evaluate like any agent
```

The network ([rl2.py](src/l2e/rl2.py)) is a recurrent core with a policy head and a value head. At each step it reads the previous action (one-hot), the previous payout and the time `t / H`, so its hidden state is its only memory of the game. The core is picked by config (`conf/model/gru.yaml`, `lstm.yaml`): any module with `hidden_size`, `initial_state` and `forward(x, state)` works.

[train.py](src/l2e/train.py) trains it with A2C (advantage actor-critic with GAE and an entropy bonus annealed to 0) on `BatchedBandit`, which plays a whole batch of games at once in torch. Every game of every batch gets a new `theta` from the prior, so the network has to learn how to explore rather than which arm is good. The network reads the sampled payouts, but by default (`expected_reward: true`) the loss uses the expected reward `theta[a]`, which the simulator knows: the gradient is the same on average, with less variance. In the H = 20 study it made no measurable difference (same learning curve and final regret), so `expected_reward=false`, plain RL² without privileged information, is just as good there.

Every `val_every` updates the greedy and the sampled policy play the same validation games (`val_task_seed: 1`, the tasks of `grid_search.py`, with fixed payouts and action samples), and the checkpoint with the lowest validation pseudo-regret of the greedy policy (`greedy: true`) is saved as `model.pt`, with the full config. The greedy policy is the better one (see the study below), so evaluate with `agent.greedy=true`. `train_log.csv` has the learning curve. Report results on `task_seed: 0`, as for the baselines.

### RL² study (H = 20)

```bash
uv run python scripts/rl2_sweep.py multirun/<date>_rl2_h20 --workers 5    # 30 training runs, resumable
uv run python scripts/rl2_study.py multirun/<date>_rl2_h20 --episodes 100000   # test every checkpoint
uv run python scripts/plot_rl2_study.py multirun/<date>_rl2_h20           # figures/
```

The sweep trains batch size {1024, 4096, 8192} × updates {3000, 6000, 12000} × 3 seeds, plus `expected_reward=false` at batch 1024 and 6000 updates. `rl2_study.py` tests every checkpoint on 100,000 games of `task_seed: 0` with the protocol of the baselines, and pairs each game with Bayes-optimal and tuned UCB1, which plays the same games: these paired gaps are about 3 times more precise than a difference of two regrets. Results (`summary.md`, regret: mean ± sd over 3 seeds):

- With enough training, greedy RL² is within 0.01 of Bayes-optimal (regret 0.910 against 0.903, out of an expected total reward of about 12.4). For 12 of the 30 runs, the gap is not significant on 100,000 games. Tuned UCB1 is 0.016 ± 0.005 above Bayes-optimal and Thompson sampling 0.51.
- What matters is the number of training games, not the batch size. At equal games the batch sizes are tied, so a large batch wins in time, since it plays more games per second on a GPU (Mac, alone: 77k, 225k and 312k games/s at batch 1024, 4096 and 8192). Hence the default: batch 8192, 6000 updates (49M games, 2.6 min alone on a Mac GPU, gap 0.007 ± 0.002). Below ~6M games, the regret and its variance across seeds go up.
- The greedy policy is always better than the sampled one (0.91 against 0.92 to 1.04), and much more stable across seeds.
- Training on the expected reward made no measurable difference (0.917 ± 0.002 against 0.918 ± 0.003 with the payout).
- The training times written by the runs are not comparable: 5 runs shared the GPU, and the machine went to sleep during the sweep.

### Reproducibility

Every POMDP that uses randomness takes `seed: ${env_seed}` in its YAML, and every agent that does takes `seed: ${agent_seed}`, both derived from the master `seed` (see "Experiments" above). Code that builds the env and agent from a composed config without going through `main` (e.g. a test or a script using Hydra's `compose`) must call `split_seeds(cfg)` first. Hydra saves the full config of every run, and `evaluate` saves raw results (`results.npz`), so figures are made by separate scripts that read these files, and can be regenerated without rerunning anything.
