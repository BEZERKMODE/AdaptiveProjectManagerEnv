# Examples

Training scripts that use the environment as an RL environment. They are not
part of the installed package and need optional extras.

## `train_ppo.py`: MaskablePPO on the Gymnasium wrapper

Trains sb3-contrib's `MaskablePPO` on `ProjectManagerGymEnv`
(`apm_env/gym_env.py`), with the wrapper's `action_masks()` so the agent only
picks choices the environment accepts. Runs on CPU.

```bash
uv sync --extra rl-train        # gymnasium, stable-baselines3, sb3-contrib (and PyTorch)

# One fixed scenario
uv run python examples/train_ppo.py --scenario easy --timesteps 5000 --eval-every 1000 \
    --output-dir outputs/ppo_easy

# Generated projects (training draws train-split seeds; evaluation uses
# --eval-projects held-out test-split projects)
uv run python examples/train_ppo.py --scenario generated_easy --timesteps 20000 \
    --eval-every 5000 --eval-projects 10 --output-dir outputs/ppo_generated_easy

# A whole curriculum stage (apm_env/tasks/curriculum.py)
uv run python examples/train_ppo.py --curriculum-stage easy --timesteps 100000
```

Options: `--scenario` (repeatable) and `--curriculum-stage` (repeatable) pick
the training scenarios (one is drawn per episode), `--timesteps`, `--seed`,
`--eval-every`, `--eval-projects`, and the PPO settings `--n-steps`,
`--batch-size`, `--learning-rate`. Before training, at every `--eval-every`
steps and at the end it plays the current policy (deterministic, masked) on
each scenario: a fixed scenario once, a generated one on the first
`--eval-projects` projects of the test split. The heuristic and random
policies play the same episodes once, as baselines. It writes `model.zip`,
`eval_scores.csv` (one row per evaluation episode; the baselines have
`timesteps` -1) and `summary.csv` (mean score per evaluation point and
policy) to `--output-dir`.

### Smoke runs (not benchmark results)

`results/` holds the CSVs of two short runs made to check that the script
works end to end, on an Apple M3 CPU, seed 0, default PPO settings
(stable-baselines3 / sb3-contrib 2.9.2, PyTorch 2.15.0). They are far too
short, with too few evaluation episodes and a single seed, to say how well
PPO does on this environment; treat them as a smoke test only.

| Run | Steps | Wall time (whole script) | Untrained (step 0) | Final PPO | Heuristic | Random |
|---|---|---|---|---|---|---|
| `ppo_smoke_easy`: `--scenario easy --timesteps 5000 --eval-every 1000` | 5,120 | 15 s | 0.371 | 0.894 | 0.893 | 0.239 |
| `ppo_smoke_generated_easy`: `--scenario generated_easy --timesteps 20000 --eval-every 5000 --eval-projects 10` | 20,480 | 47 s | 0.478 | 0.677 | 0.774 | 0.396 |

Scores are mean final scores over the evaluation episodes: 1 episode for the
fixed `easy` scenario (so its numbers are single episodes, and swing between
0.88 and 0.92 from one evaluation point to the next), 10 held-out
test-split projects for `generated_easy`. On the generated projects the
short run is still below the heuristic.
