# Examples

A tutorial notebook and training scripts that use the environment as an RL
environment. They are not part of the installed package; the training scripts
need optional extras.

## `first_policy.ipynb`: write your first policy

Start here. Builds a small rule-based `Policy`, plays it and compares its score
with the built-in baselines; needs no extras (Jupyter to open it). The code
cells are run by `tests/test_first_policy_notebook.py`.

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

## `grpo_train.py`: fine-tune an LLM with GRPO (sketch, not run)

**This script has not been run end to end**: it was written on a machine
without a GPU, so no model was downloaded or trained and there are no
results. What is tested (`tests/test_grpo_example.py`, no model needed) is
its reward function, with stub generators, and that its `GRPOConfig` is
valid for the locked TRL version.

How it works: each training prompt is one day of a project, in exactly the
prompts `inference.py` sends (`build_system_prompt`, `build_user_prompt`);
the project is reset and played up to that day by the heuristic policy. The
model replies with the day's action JSON (`action_json_schema`, parsed by
`parse_action_response`). The reward function `EpisodeReward` plays that
action, then the rest of the episode, and returns the final score (0-1); an
invalid reply scores 0. By default the heuristic plays the remaining days
(cheap: the reward is "this action, then the baseline"); pass
`EpisodeReward(generator=...)`, any `(system_prompt, user_prompt) -> reply`
callable such as a client of a vLLM server running the policy, to have the
model play them too (`max_generated_days` caps the cost).

Requirements:

- the `llm-train` extra: `uv sync --extra llm-train` (TRL, transformers,
  datasets, accelerate; PyTorch comes with them);
- an NVIDIA GPU. As a rough guide, full fine-tuning of a 0.5B model such as
  the default `Qwen/Qwen2.5-0.5B-Instruct` with 8 generations per prompt
  needs about 24 GB of GPU memory; larger models need more, or LoRA
  (`peft`) and/or `--use-vllm` (which also needs `vllm` installed). These
  figures are estimates, not measured here;
- network access to download the model from the Hugging Face Hub.

The command:

```bash
uv sync --extra llm-train
uv run python examples/grpo_train.py --model Qwen/Qwen2.5-0.5B-Instruct \
    --scenario easy --scenario generated_easy --projects 32 --days 0 3 6 \
    --max-steps 200 --num-generations 8 --batch-size 8 --output-dir outputs/grpo
```

It saves the fine-tuned model to `--output-dir`. To evaluate it, serve it
with an OpenAI-compatible server (e.g. vLLM) and run `inference.py` against
it (`--model`, `--base-url`), so the score is comparable with the
[leaderboard](../docs/LEADERBOARD.md).
