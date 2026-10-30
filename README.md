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

Run anything through `uv run` so it uses the project environment, with no manual activation needed:

```bash
uv run python path/to/script.py
uv run aa228              # compare agents (src/aa228/evaluate.py:main)
uv run pytest             # run the tests
```

If you'd rather activate the venv yourself:

```bash
source .venv/bin/activate
```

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
src/aa228/
  pomdp.py          # POMDP base class: model (S, A, O, T, R, Z, gamma, b0) + simulator
  bandit.py         # Bernoulli bandit with Beta priors, as a POMDP
  agents.py         # Agent interface (policy over beliefs) and agents
  evaluate.py       # play games, compare agents
tests/              # pytest tests
pyproject.toml      # project metadata and dependencies
uv.lock             # locked dependency versions (commit this)
```

## How the code fits together

Two interfaces, and one loop that connects them:

- **`POMDP`** ([pomdp.py](src/aa228/pomdp.py)) is the problem. It holds the full model (states, actions, observations, `transition` T, `observation` Z, `reward` R, `discount`, `horizon`, and `sample_initial_state` for the initial belief b0) and a simulator (`reset(state)`, then `step(action) -> (obs, reward, done)`).
- **`Agent`** ([agents.py](src/aa228/agents.py)) is a policy. `reset(pomdp)` starts a new episode and gives the agent the model, `act()` picks an action from the agent's belief (or history), and `update(action, obs, reward)` updates that belief.
- **`play` / `evaluate`** ([evaluate.py](src/aa228/evaluate.py)) run the loop below for any agent and any POMDP:

```
pomdp.reset(s0); agent.reset(pomdp)
repeat until done:
    a = agent.act()
    obs, r, done = pomdp.step(a)
    agent.update(a, obs, r)
```

For the bandit, the hidden state is `theta` (the payout probability of each arm), drawn from the Beta priors, so b0 is the prior and a meta-RL "task" is just an initial state. The observation is the payout, 0 or 1. All agents are evaluated on the same list of initial states so their scores are directly comparable.

### Adding an agent

Subclass `Agent`, keep its belief as attributes, and add it to the `agents` dict in `evaluate.main`. Nothing else changes. For example, a greedy agent whose belief is the win and loss counts:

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

An agent that only uses `pomdp.actions` works on any POMDP. One that reads `pomdp.alphas` is bandit-specific, which is fine for bandit baselines.

### Adding an environment

Subclass `POMDP`: set `states` (or `None` if continuous), `actions`, `observations`, `horizon`, and implement `sample_initial_state`, `transition`, `observation` and `reward`. The default `generate(s, a)` samples from these explicit models. Override it when sampling directly is faster, or when the received reward is random rather than its expectation (the bandit does both). Override `is_terminal` if episodes can end before the horizon.

### Planned pieces and where they go

- **Baselines (greedy, Thompson sampling, UCB1):** agents in `agents.py`, like the example above.
- **Exact Bayes-optimal policy:** in `dp.py`. Write the belief MDP of the bandit (state = counts `(w0, l0, w1, l1)`, fully observed, win probability = posterior mean), solve it by backward induction, and wrap the resulting table in an agent that tracks its counts in `update` and looks up its action in `act`. The agent then plays in the regular `BernoulliBandit`, so it is evaluated on the same `theta`s as everyone else. Keep the solver generic over finite-horizon MDPs, and test it (state count = 10,626 for H = 20, brute force for small H).
- **RL² agent:** in `rl2.py`. The GRU network, the actor-critic training loop, and a batched (torch) version of the bandit for fast training. After training, wrap the frozen network in an `Agent` whose belief is the GRU hidden state, so it is evaluated by the same `evaluate`.
- **Another environment, e.g. exploring a room:** in its own file. Two things will need to change. `reset` should return an initial observation (the starting position). And `evaluate` needs a "trial" of several episodes in the same task, where the agent's memory is reset per task, not per episode.

### Reproducibility

Pass a `seed` to every POMDP and agent that uses randomness, and save raw results (e.g. `.npz` or CSV) separately from the plots, so figures can be regenerated and experiments rerun from the report's description.
