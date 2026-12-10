# Extending the Environment

This guide walks through the four supported ways to extend
`AdaptiveProjectManagerEnv`—adding a rule-based policy, authoring a scenario,
plugging in an RL library, or adding an optional simulation mechanic—while
keeping `SCORING_VERSION`, golden trajectories, and CI checks intact.

For environment internals and field schemas, see
[Architecture](Architecture.md), [Tasks](Tasks.md),
[State and actions](State_Actions.md), and [API reference](API.md).

---
## 1. Add a Rule-Based Policy

Built-in policies live in `apm_env/policies/` and implement the `Policy`
abstract base class from `apm_env/policies/base.py`.

1. **Create your policy module** (for example `apm_env/policies/my_policy.py`)
   by subclassing `Policy`:

   ```python
   from typing import Optional

   from apm_env.models import ProjectAction, ProjectObservation
   from apm_env.policies.base import Policy


   class MyPolicy(Policy):
       name = "my_policy"
       deterministic = True

       def reset(self, seed: Optional[int] = None) -> None:
           # Reset any per-episode state or RNG here.
           super().reset(seed)

       def act(self, observation: ProjectObservation) -> ProjectAction:
           # Return a valid ProjectAction for the current observation.
           return ProjectAction(assignments=[], contingency="none")
   ```

2. **Register it in `apm_env/policies/__init__.py`:**
   Import `MyPolicy`, add it to `__all__`, and register it in `POLICY_REGISTRY`
   (entries must be zero-argument constructible):

   ```python
   from apm_env.policies.my_policy import MyPolicy

   POLICY_REGISTRY: Dict[str, Callable[[], Policy]] = {
       HeuristicPolicy.name: HeuristicPolicy,
       RandomPolicy.name: RandomPolicy,
       IdlePolicy.name: IdlePolicy,
       MyPolicy.name: MyPolicy,
   }
   ```

3. **Evaluate against existing baselines** with `scripts/evaluate.py`:

   ```bash
   uv run python scripts/evaluate.py --policies my_policy heuristic --seeds 10
   ```

   To evaluate on held-out generated projects, pass `--split test --n 20`.

---
## 2. Add a New YAML Scenario

Hand-authored scenarios live in `apm_env/tasks/scenarios/` (for example
`easy.yaml`, `medium.yaml`, `hard.yaml`) and are parsed by
`apm_env/tasks/loader.py`.

1. **Create `<scenario_name>.yaml`** under `apm_env/tasks/scenarios/` defining
   the scenario metadata, `team`, `tasks` (effort, dependencies, skills),
   `scheduled_events`, and `risks` (or optional `sim_config` / `stakeholders`).
   See [Tasks](Tasks.md) for the full schema.

2. **Understand validation rules** (`apm_env/tasks/validation.py`):
   - Initial `tasks` and tasks introduced via `add_task` events are checked
     together for duplicate or dangling task IDs (dependency cycles are caught
     at environment reset).
   - `scheduled_events` must use supported `EVENT_TYPES`
     (`employee_unavailable`, `task_effort_increase`, `add_task`,
     `burnout_check`) and valid optional `risk_id` references.
   - Optional `sim_config` overrides must match `SimConfig`
     (`apm_env/tasks/sim_config.py`), and `stakeholders` must reference valid
     scenario tasks.

3. **Verify scenario loading and registry checks:**

   ```bash
   uv run python scripts/local_verify.py
   ```

4. **Check solvability and record baseline scores** using `scripts/solve.py`
   and `scripts/benchmark.py`:

   ```bash
   uv run python scripts/solve.py --scenarios <scenario_name> --output outputs/solve.json
   uv run python scripts/benchmark.py --baselines-only --scenarios <scenario_name>
   ```

   Update `docs/best_known_scores.json` and `docs/leaderboard.json` /
   [Leaderboard](LEADERBOARD.md) when adding a shipped scenario.

---

## 3. Plug In a New RL Library

The Gymnasium wrapper is implemented in `apm_env/gym_env.py` and requires the
`rl` extra (`uv sync --extra rl`).

1. **Register and create the environment:**

   ```python
   import gymnasium as gym
   import apm_env.gym_env  # registers "apm_env/ProjectManager-v0"

   env = gym.make("apm_env/ProjectManager-v0", task_id="generated_easy")
   obs, info = env.reset(seed=0)
   ```

2. **Use `action_masks()` for invalid-action masking:**
   `ProjectManagerGymEnv.action_masks()` returns a flat boolean mask array for
   the `MultiDiscrete` action space (compatible with `sb3-contrib`'s
   `MaskablePPO` / `ActionMasker`; see `examples/train_ppo.py` for a full
   example):

   ```python
   masks = env.unwrapped.action_masks()
   ```

   For vectorized environments, use `make_vec_env(..., split=...)` and
   `vec_action_masks(vec_env)` from `apm_env.gym_env`.

3. **Follow the train/test seed split protocol** (`apm_env/tasks/splits.py`):
   - **Training & tuning (`split="train"`):** `TRAIN_SEEDS = range(0, 1_000_000)`
   - **Held-out evaluation (`split="test"`):** `TEST_SEEDS = range(1_000_000, 2_000_000)`

   Generated scenarios default to `TRAIN_SEEDS`. Always pass `split="test"`
   when evaluating trained agents and never train or tune hyperparameters on
   `TEST_SEEDS`.

---

## 4. Add an Optional Simulation Mechanic

Scores are only comparable within a single `SCORING_VERSION`
(`apm_env/graders/version.py`, currently `"2"`). New mechanics (such as
`scope_negotiation` or `quality_tracking`) must be opt-in per scenario so
existing shipped scenarios keep identical scores:

1. **Gate the mechanic behind `SimConfig` (`apm_env/tasks/sim_config.py`)**
   with a default of disabled (`False`), so no shipped scenario activates it
   unintentionally.
2. **Add an exploit test** in `tests/test_exploit_policies.py` confirming that
   degenerate policies cannot abuse the new mechanic to beat `HeuristicPolicy`.
3. **Verify golden trajectories and tests stay unchanged:**

   ```bash
   uv run pytest
   uv run python scripts/regen_golden.py   # every line must print SAME
   ```

   If your change intentionally alters existing shipped scores or step rewards,
   follow the full **Scoring changes** checklist in
   [CONTRIBUTING.md](https://github.com/VirusHacks/AdaptiveProjectManagerEnv/blob/main/CONTRIBUTING.md)
   (bump `SCORING_VERSION`, run `scripts/regen_golden.py --write`, and update
   baselines).
