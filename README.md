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
  protocol.py       # test protocol of the reported results, exact gap to Bayes-optimal
  report.py         # tables and figures from a directory of runs (l2e-report)
  paper.mplstyle    # matplotlib style for paper figures
conf/               # Hydra configs
  evaluate.yaml     # top-level config: defaults, number of episodes, seeds
  baselines.yaml    # sweep over all baseline agents
  train.yaml        # RL2 training: A2C hyperparameters, validation, seeds
  env/              # one YAML per environment
  agent/            # one YAML per agent
  model/            # one YAML per recurrent core of the RL2 network
scripts/            # one script per result of the report, in the order they run
  grid_search.py          # tune the baselines on validation tasks (plot_grid_search.py: its figures)
  rl2_sweep.py            # train a grid of RL2 runs
  rl2_study.py            # test every run of a study (plot_rl2_study.py: learning, budget, ablation)
  eval_main_table.py      # main table, cumulative regret, exact gaps
  eval_generalization.py  # prior shift, horizon shift, 3 arms
  probe_hidden_state.py   # what the RL2 memory encodes
  benchmark_compute.py    # offline and online cost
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

[train.py](src/l2e/train.py) trains it with A2C (advantage actor-critic with GAE and an entropy bonus annealed to 0) on `BatchedBandit`, which plays a whole batch of games at once in torch. Every game of every batch gets a new `theta` from the prior, so the network has to learn how to explore rather than which arm is good. The network reads the sampled payouts, and by default (`expected_reward: false`) so does the loss: plain RL², with no information the agent could not have. `expected_reward=true` makes the loss use the expected reward `theta[a]` instead, which the simulator knows: the gradient is the same on average, with less variance. In the H = 20 study it made no measurable difference (same learning curve and final regret).

Every `val_every` updates the greedy and the sampled policy play the same validation games (`val_task_seed: 1`, the tasks of `grid_search.py`, with fixed payouts and action samples), and the checkpoint with the lowest validation pseudo-regret of the greedy policy (`greedy: true`) is saved as `model.pt`, with the full config. The greedy policy is the better one (see the study below), so evaluate with `agent.greedy=true`. `train_log.csv` has the learning curve. Report results on `task_seed: 0`, as for the baselines.

### RL² study (H = 20)

```bash
D=multirun/<date>_rl2_h20
uv run python scripts/rl2_sweep.py $D --expected-reward true      # 27 training runs, resumable
uv run python scripts/rl2_sweep.py $D --batch-size 1024 8192 --updates 6000 --expected-reward false
uv run python scripts/rl2_study.py $D --episodes 100000           # test every checkpoint
uv run python scripts/plot_rl2_study.py $D                        # figures/
```

The sweep trains batch size {1024, 4096, 8192} × updates {3000, 6000, 12000} × 3 seeds with `expected_reward=true` (the default at the time), and the ablation `expected_reward=false` at 6000 updates, batch 1024 and 8192. Other horizons: `rl2_sweep.py <dir> --batch-size 8192 --updates 6000 12000 24000 -- env.horizon=50`. `rl2_study.py` tests every checkpoint on 100,000 games of `task_seed: 0` with the protocol of the baselines, and pairs each game with Bayes-optimal and tuned UCB1, which plays the same games: these paired gaps are about 3 times more precise than a difference of two regrets. Results (`summary.md`: mean ± sd over 3 seeds; the exact gap is explained under "Results of the report"):

- Greedy RL² at the default (batch 8192, 6000 updates, payout) is 0.0033 ± 0.0005 above Bayes-optimal, 3 times closer than tuned UCB1 (0.0106) and far from Thompson sampling (0.499), for a Bayes-optimal regret of 0.90.
- 3000 updates are too few whatever the batch: at 24.6M games, batch 8192 × 3000 updates gives 0.0076 and batch 4096 × 6000 updates 0.0038. From 6000 updates on, the gap goes down with the number of games: 0.005 at 6 to 12M games, 0.003 to 0.004 at 25 to 50M, 0.0024 at 98M. A large batch is faster per game on a GPU (Mac, alone: 77k, 225k and 312k games/s at batch 1024, 4096 and 8192), hence the default.
- The greedy policy is always better than the sampled one (0.91 against 0.92 to 1.04), and much more stable across seeds.
- Training on the expected reward made no significant difference: 0.0030 ± 0.0013 against 0.0033 ± 0.0005 with the payout at batch 8192, 0.0054 ± 0.0010 against 0.0081 ± 0.0029 at batch 1024.
- The training times written by the runs are not comparable: 5 runs shared the GPU, and the machine went to sleep during the sweep. `benchmark_compute.py` measures them alone.

Same study at H = 50 and 100 (batch 8192, 6000 / 12000 / 24000 updates, payout):

- H = 50: RL² needs 24000 updates (197M games) to beat tuned UCB1: 0.028 ± 0.005 against 0.043 (Thompson 0.79). With 12000 updates it is tied (0.044 ± 0.018).
- H = 100: training is unstable. After 10M games, the validation regret of every seed keeps jumping between 1.9 and 8 to 14, and is above 3 at 14 to 29% of the validations (`figures/rl2_learning.png`), and the best checkpoint is 0.18 to 0.25 above Bayes-optimal, twice the gap of tuned UCB1 (0.097). A lower learning rate or a wider GRU does not fix it (one seed, 12000 updates, `multirun/2026-11-30_h100_diag`): with lr 3e-4 the best validation regret is 1.99 (1.96 to 1.98 by default), and a GRU of 128 reaches 1.91 at update 2400, then diverges (2.71 at the end). Tuned UCB1 is at 1.84 on these games.

### Results of the report

All the reported numbers follow one protocol ([protocol.py](src/l2e/protocol.py)): test tasks from `task_seed: 0`, seeds 0, 1, 2 (simulator and agents), every agent on the same games, baselines at the hyperparameters of the grid search, and RL² at the config of its study with the lowest validation regret (`best_runs`), never picked on the test tasks.

The gap to Bayes-optimal is measured exactly (`advantages`): along the games of a policy, the Bayes-optimal advantage `max Q*(s, .) - Q*(s, a)` of each action, from the solved belief MDP, sums to its expected regret above Bayes-optimal (performance difference lemma). This holds for any policy that acts on its history, including random ones. It has no payout noise, so it is about 10 times more precise than the difference of two measured regrets: at H = 20 the paired regret difference of RL² is 0.010 ± 0.005 on 100,000 games, its exact gap 0.0033 ± 0.0004 on 30,000.

```bash
uv run python scripts/grid_search.py --out multirun/grid_search/grid_search.csv          # baselines, 2 arms
uv run python scripts/grid_search.py --arms 3 --horizons 20 50 --max-epsilon 1 --out multirun/grid_search/grid_search_k3.csv
uv run python scripts/eval_main_table.py         # all agents at H = 20, 50, 100: table, cumulative regret, exact gaps
uv run python scripts/eval_generalization.py     # prior shift, horizon shift, 3 arms
uv run python scripts/probe_hidden_state.py      # what the RL² memory encodes
uv run python scripts/benchmark_compute.py       # offline and online cost (on an idle machine)
```

They write to `final_submission/figures/` (`--out` to change it). The RL² runs they read are trained by `rl2_sweep.py` (see the docstrings for the directories).

Results (10,000 test tasks per setting, each played with 3 seeds; ± is a 95% CI over tasks unless stated):

- **Main table** (`results.md`, `gaps.csv`, `cumulative.pdf`). Exact gap to Bayes-optimal:

  | H | RL² | UCB1 (tuned) | ε-greedy (tuned) | Thompson | Bayes-optimal regret |
  |---|---|---|---|---|---|
  | 20 | **0.0033 ± 0.0001** | 0.0107 ± 0.0003 | 0.109 | 0.50 | 0.90 |
  | 50 | **0.029 ± 0.001** | 0.043 ± 0.001 | 0.39 | 0.79 | 1.35 |
  | 100 | 0.212 ± 0.007 | **0.098 ± 0.002** | 0.86 | 1.04 | 1.77 |

  RL² per training seed: 0.0029 to 0.0036, 0.023 to 0.034, 0.19 to 0.25.

- **Prior shift, H = 20** (`prior_shift.pdf`, `prior_shift.csv`). RL² trained on Beta(1,1) plays like the Bayes-optimal agent of its training prior, a little worse: 0.072 against 0.064 on Beta(1,5), 0.106 / 0.093 on Beta(5,1), 0.020 / 0.019 on Beta(5,5), 0.013 / 0.008 on Beta(.5,.5). On the decisions where the Bayes agents of the true and of the training prior strictly disagree (2 to 15% of the decisions), it follows the training prior 72 to 99.6% of the time; RL² retrained on the test prior follows the true prior 82 to 98% of the time, and is 0.002 to 0.006 above it. On Beta(2,1)/Beta(1,2), the tie-break matters: greedy RL² always starts with arm 1, any first pull is optimal under Beta(1,1), and that first pull alone costs 0.29. Its gap (0.53) lies between the training-prior Bayes agent that starts with arm 0 (0.28) and the one that starts with arm 1, like RL² (0.61).
- **Horizon shift** (`generalization.csv`). RL² trained at H = 20 (it reads t / H) is 0.006 above Bayes-optimal at H = 10, 0.060 at H = 50 (0.029 when trained at H = 50, UCB1 0.043), 0.24 at H = 100 (0.21 trained at H = 100, UCB1 0.098). Per seed, training at the target horizon is better at H = 50 (0.023 to 0.034 against 0.039 to 0.089), not at H = 100 (0.19 to 0.25 against 0.16 to 0.40).
- **3 arms**: at H = 20, RL² is 0.016 above Bayes-optimal, UCB1 0.022, ε-greedy 0.20, Thompson 0.92. At H = 50 the belief MDP (32M states) is above the 5M states we let our dict-based solver take: RL² and UCB1 are tied (regret 2.334 against 2.346, paired difference -0.012 ± 0.033).
- **What the memory encodes, H = 20** (`probe_r2.pdf`, `probe_pca.pdf`, `probe_results.csv`; mean of the 3 seeds). Linear probes, R² within time steps, RL² / untrained network on the same games / last 3 transitions: counts 0.992 / 0.982 / 0.647, posterior means 0.997 / 0.973 / 0.771, Bayes Q-gap 0.996 / 0.970 / 0.891 (memories whitened: with raw features, the ridge hides what the untrained network keeps in low-variance directions, and it falls to 0.90 on the counts). A random GRU already holds the history (the reservoir effect of Mikulik et al. 2020); training puts the belief in a few directions: the Q-gap is read from 1 principal component with R² 0.90 (untrained 0.75), from 4 with 0.98 (0.76). The policy is nearly a function of the counts, whatever their order: they explain 99.7% of the within-time variance of the logit gap (untrained 92 to 97%). RL² departs from Bayes-optimal on 1.8% of its decisions (98.1% agreement where Bayes-optimal is not tied), 72% of them near-ties (|ΔQ| < 0.01) that make 32% of its loss.
- **Cost** (`compute_*.csv`, Mac alone). Backward induction: 10,626 / 316k / 4.6M belief states and 0.02 / 0.7 / 12 s for 2 arms at H = 20 / 50 / 100, 230k states and 0.65 s for 3 arms at H = 20. The states grow as C(H + 2K, 2K): 3 arms at H = 100 have 1.7 billion, 4 arms 352 billion (15 days at the same speed per state). RL² training at batch 8192 takes 28 / 62 / 124 ms per update at H = 20 / 50 / 100, the same with 3 arms: 2.8 min for the H = 20 config, 25 min at H = 50 (24000 updates). Per decision, on one CPU thread: Bayes-optimal (table lookup) 0.5 µs, UCB1 2.4 µs, RL² 22 µs.

### Reproducibility

Every POMDP that uses randomness takes `seed: ${env_seed}` in its YAML, and every agent that does takes `seed: ${agent_seed}`, both derived from the master `seed` (see "Experiments" above). Code that builds the env and agent from a composed config without going through `main` (e.g. a test or a script using Hydra's `compose`) must call `split_seeds(cfg)` first. Hydra saves the full config of every run, and `evaluate` saves raw results (`results.npz`), so figures are made by separate scripts that read these files, and can be regenerated without rerunning anything.
