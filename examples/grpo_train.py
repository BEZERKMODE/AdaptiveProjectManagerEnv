"""
Fine-tune an LLM against the environment with GRPO (plan #117). A SKETCH:
it has not been run end to end (no GPU was available when it was written);
only its reward function is tested (tests/test_grpo_example.py).

Each training prompt is one day of a project, in the exact prompts
inference.py uses (build_system_prompt, build_user_prompt): the project is
reset and played up to ``start_day`` by the heuristic policy, then the model
answers with that day's action JSON (action_json_schema). The reward
function plays the model's action on that day and the rest of the episode
with a continuation, and returns the episode's final score (0-1):

- continuation "heuristic" (the default): the remaining days are played by
  the heuristic policy, so the reward is the final score of "this action,
  then the baseline". Cheap: no extra generation.
- a Generator (any ``(system_prompt, user_prompt) -> reply`` callable): the
  remaining days are answered by it, parsed like inference.py does (with the
  heuristic as the fallback for invalid replies), up to
  ``max_generated_days``. Point it at the policy being trained (e.g. a vLLM
  server) to score whole model-played episodes, at many generations per
  reward.

A reply that isn't a valid action gets ``invalid_reward`` (0.0).

The reward part (EpisodeReward, build_dataset) needs only the core
dependencies; train() needs the ``llm-train`` extra (TRL, transformers,
datasets, accelerate) and, in practice, a GPU::

    uv sync --extra llm-train
    uv run python examples/grpo_train.py --model Qwen/Qwen2.5-0.5B-Instruct \\
        --scenario easy --scenario generated_easy --projects 32 --max-steps 200 \\
        --output-dir outputs/grpo

See examples/README.md for the requirements.
"""

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from apm_env.models import ProjectAction, ProjectObservation  # noqa: E402
from apm_env.policies import HeuristicPolicy  # noqa: E402
from apm_env.server.environment import AdaptiveProjectManagerEnv  # noqa: E402
from apm_env.tasks import TASK_REGISTRY, is_seeded  # noqa: E402
from apm_env.tasks.splits import split_seeds  # noqa: E402
from inference import (  # noqa: E402
    action_json_schema,
    build_system_prompt,
    build_user_prompt,
    parse_action_response,
)

#: (system_prompt, user_prompt) -> the reply text (an action JSON)
Generator = Callable[[str, str], str]

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


# ----------------------------------------------------------------- episodes


def reset_env(
    task_id: str, scenario_seed: Optional[int]
) -> Tuple[AdaptiveProjectManagerEnv, ProjectObservation]:
    """A fresh environment reset to the scenario (a generated one at ``scenario_seed``)."""
    env = AdaptiveProjectManagerEnv()
    if is_seeded(TASK_REGISTRY[task_id]):
        obs = env.reset(task_id=task_id, seed=scenario_seed or 0)
    else:
        obs = env.reset(task_id=task_id)
    return env, obs


def advance(
    env: AdaptiveProjectManagerEnv, obs: ProjectObservation, days: int
) -> ProjectObservation:
    """Play ``days`` days with the heuristic policy (fewer if the episode ends)."""
    policy = HeuristicPolicy()
    for _ in range(days):
        if obs.done:
            break
        obs = env.step(policy.act(obs))
    return obs


def prompts(env: AdaptiveProjectManagerEnv, obs: ProjectObservation) -> Tuple[str, str]:
    """The system and user prompt inference.py would send for this observation."""
    show_risks = bool(env.STOCHASTIC_RISKS or env.RISK_MITIGATION)
    user = build_user_prompt(
        day=obs.day,
        days_remaining=obs.days_remaining,
        budget_remaining=obs.budget_remaining,
        project_completion=obs.project_completion,
        average_burnout=obs.average_burnout,
        tasks=obs.tasks,
        employees=obs.employees,
        message=obs.message,
        risks=obs.risks if show_risks else None,
        stakeholders=obs.stakeholders,
    )
    return build_system_prompt(env), user


def completion_text(completion: Any) -> str:
    """The reply text of a TRL completion (a string, or a list of chat messages)."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion and isinstance(completion[-1], dict):
        return str(completion[-1].get("content", ""))
    return str(completion)


@dataclass
class EpisodeReward:
    """
    TRL reward function: the final score of the episode the completion's action starts.

    Called as ``reward(prompts, completions, task_id=[...], scenario_seed=[...],
    start_day=[...], **kwargs)`` (the dataset columns from build_dataset, as
    GRPOTrainer passes them). ``generator`` plays the days after the model's
    action (see the module docstring); None means the heuristic does.
    """

    generator: Optional[Generator] = None
    #: Days the generator plays at most; the heuristic plays the rest.
    max_generated_days: Optional[int] = None
    #: Reward for a completion that isn't a valid action.
    invalid_reward: float = 0.0
    #: Counters over all calls: invalid completions, generator replies that
    #: fell back to the heuristic, and episodes scored.
    stats: Dict[str, int] = field(
        default_factory=lambda: {"invalid": 0, "fallbacks": 0, "episodes": 0}
    )

    # TRL logs each reward function under its __name__.
    __name__ = "episode_score"

    def score(
        self, reply: str, task_id: str, scenario_seed: Optional[int], start_day: int
    ) -> float:
        """The final score after playing ``reply`` on ``start_day`` (see the class docstring)."""
        action = parse_action_response(reply)
        if action is None:
            self.stats["invalid"] += 1
            return self.invalid_reward
        env, obs = reset_env(task_id, scenario_seed)
        obs = advance(env, obs, start_day)
        if obs.done:  # the prefix already finished the project
            return float(obs.final_score or 0.0)
        obs = env.step(action)
        heuristic = HeuristicPolicy()
        generated = 0
        while not obs.done:
            next_action: Optional[ProjectAction] = None
            if self.generator is not None and (
                self.max_generated_days is None or generated < self.max_generated_days
            ):
                system, user = prompts(env, obs)
                next_action = parse_action_response(self.generator(system, user))
                generated += 1
                if next_action is None:
                    self.stats["fallbacks"] += 1
            if next_action is None:
                next_action = heuristic.act(obs)
            obs = env.step(next_action)
        self.stats["episodes"] += 1
        return float(obs.final_score or 0.0)

    def __call__(
        self,
        prompts: Sequence[Any],
        completions: Sequence[Any],
        task_id: Sequence[str],
        scenario_seed: Sequence[Optional[int]],
        start_day: Sequence[int],
        **kwargs: Any,
    ) -> List[float]:
        return [
            self.score(completion_text(c), t, s, d)
            for c, t, s, d in zip(completions, task_id, scenario_seed, start_day)
        ]


def build_dataset(
    task_ids: Sequence[str], projects: int = 8, days: Sequence[int] = (0, 3, 6)
) -> List[Dict[str, Any]]:
    """
    Training rows: for each scenario (a generated one on ``projects`` train-split
    projects) and each start day, the chat prompt of that day and the columns
    EpisodeReward needs. Days past the end of an episode are skipped.
    """
    rows: List[Dict[str, Any]] = []
    for task_id in task_ids:
        seeds: List[Optional[int]] = (
            list(split_seeds("train", projects)) if is_seeded(TASK_REGISTRY[task_id]) else [None]
        )
        for seed in seeds:
            for day in days:
                env, obs = reset_env(task_id, seed)
                obs = advance(env, obs, day)
                if obs.done:
                    continue
                system, user = prompts(env, obs)
                rows.append(
                    {
                        "prompt": [
                            {"role": "system", "content": system},
                            {"role": "user", "content": user},
                        ],
                        "task_id": task_id,
                        "scenario_seed": seed,
                        "start_day": obs.day,
                    }
                )
    return rows


def action_schema_for(task_id: str) -> Dict[str, Any]:
    """The reply schema for a scenario (for guided decoding, e.g. vLLM)."""
    env, _ = reset_env(task_id, None)
    return action_json_schema(env)


# ----------------------------------------------------------------- training


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GRPO fine-tuning sketch (needs a GPU).")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model id or path")
    parser.add_argument("--scenario", action="append", default=[], help="repeatable")
    parser.add_argument("--projects", type=int, default=8, help="per generated scenario")
    parser.add_argument("--days", type=int, nargs="+", default=[0, 3, 6])
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/grpo"))
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--num-generations", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8, help="per device")
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--max-completion-length", type=int, default=384)
    parser.add_argument("--use-vllm", action="store_true", help="generate with vLLM (TRL option)")
    args = parser.parse_args(argv)
    args.scenario = args.scenario or ["easy"]
    for task_id in args.scenario:
        if task_id not in TASK_REGISTRY:
            parser.error(f"unknown scenario {task_id!r}")
    return args


def train(args: argparse.Namespace) -> None:
    """Run GRPOTrainer (needs the llm-train extra; downloads ``--model``)."""
    try:
        from datasets import Dataset
        from trl import GRPOTrainer
    except ImportError:
        sys.exit("train() needs the llm-train extra: uv sync --extra llm-train")

    dataset = Dataset.from_list(build_dataset(args.scenario, args.projects, args.days))
    trainer = GRPOTrainer(
        model=args.model,
        reward_funcs=[EpisodeReward()],
        args=make_config(args),
        train_dataset=dataset,
    )
    trainer.train()
    trainer.save_model(str(args.output_dir))


def make_config(args: argparse.Namespace) -> Any:
    """The GRPOConfig for ``args`` (needs the llm-train extra)."""
    from trl import GRPOConfig

    return GRPOConfig(
        output_dir=str(args.output_dir),
        max_steps=args.max_steps,
        num_generations=args.num_generations,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_completion_length=args.max_completion_length,
        use_vllm=args.use_vllm,
        logging_steps=5,
        save_steps=50,
        report_to="none",
    )


if __name__ == "__main__":
    train(parse_args())
