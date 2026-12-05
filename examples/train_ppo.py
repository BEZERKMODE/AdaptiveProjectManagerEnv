"""
Train a MaskablePPO agent on the Gymnasium wrapper (plan #116).

Needs the ``rl-train`` extra (sb3-contrib, which pulls in PyTorch)::

    uv sync --extra rl-train
    uv run python examples/train_ppo.py --scenario easy --timesteps 5000 \\
        --eval-every 1000 --output-dir outputs/ppo_easy

Trains on the given scenarios (``--scenario``, repeatable, and/or every
scenario of a ``--curriculum-stage``), and every ``--eval-every`` steps plays
the current policy (deterministic, masked) on each scenario: a fixed scenario
once, a generated one on ``--eval-projects`` projects of the held-out test
split. The heuristic and random baselines play the same episodes once at the
start. Writes, in ``--output-dir``:

- ``model.zip``: the final policy (``MaskablePPO.load``);
- ``eval_scores.csv``: one row per evaluation episode (timesteps, policy,
  task_id, scenario_seed, final_score); the baselines have timesteps -1;
- ``summary.csv``: mean final score per evaluation point and policy.
"""

import argparse
import csv
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

try:
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.env_util import make_vec_env as make_sb3_vec_env
except ImportError:  # pragma: no cover - depends on the extra
    sys.exit("This example needs the rl-train extra: uv sync --extra rl-train")

from apm_env.gym_env import ProjectManagerGymEnv  # noqa: E402
from apm_env.policies import HeuristicPolicy, RandomPolicy, run_episode  # noqa: E402
from apm_env.tasks import TASK_REGISTRY, is_seeded  # noqa: E402
from apm_env.tasks.curriculum import CURRICULUM  # noqa: E402
from apm_env.tasks.splits import split_seeds  # noqa: E402

FIELDS = ["timesteps", "policy", "task_id", "scenario_seed", "final_score"]

# (task_id, scenario_seed or None)
Episode = Tuple[str, Optional[int]]


def eval_episodes(task_ids: List[str], projects: int) -> List[Episode]:
    """Each fixed scenario once, each generated one on ``projects`` test-split projects."""
    episodes: List[Episode] = []
    for task_id in task_ids:
        if is_seeded(TASK_REGISTRY[task_id]):
            episodes.extend((task_id, seed) for seed in split_seeds("test", projects))
        else:
            episodes.append((task_id, None))
    return episodes


def play_model(model: Any, env: ProjectManagerGymEnv, episode: Episode) -> float:
    """Final score of the model's deterministic, masked policy on one episode."""
    task_id, scenario_seed = episode
    options: Dict[str, Any] = {"task_id": task_id}
    if scenario_seed is not None:
        options["scenario_seed"] = scenario_seed
    obs, info = env.reset(seed=0, options=options)
    done = False
    while not done:
        action, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
        obs, _, done, truncated, info = env.step(action)
        done = done or truncated
    return float(info["final_score"])


def baseline_rows(episodes: List[Episode], seed: int) -> List[Dict[str, Any]]:
    rows = []
    for policy in (HeuristicPolicy(), RandomPolicy(seed)):
        for task_id, scenario_seed in episodes:
            outcome = run_episode(policy, task_id, seed=seed, scenario_seed=scenario_seed)
            rows.append(
                {
                    "timesteps": -1,
                    "policy": policy.name,
                    "task_id": task_id,
                    "scenario_seed": scenario_seed,
                    "final_score": round(outcome.final_score, 4),
                }
            )
    return rows


class EvalCallback(BaseCallback):
    """Evaluate the policy before training, every ``every`` steps and at the end."""

    def __init__(self, every: int, env: ProjectManagerGymEnv, episodes: List[Episode]) -> None:
        super().__init__()
        self.every = every
        self.eval_env = env
        self.episodes = episodes
        self.rows: List[Dict[str, Any]] = []
        self._last = -1

    def evaluate(self) -> None:
        scores = []
        for episode in self.episodes:
            score = play_model(self.model, self.eval_env, episode)
            scores.append(score)
            self.rows.append(
                {
                    "timesteps": self.num_timesteps,
                    "policy": "maskable_ppo",
                    "task_id": episode[0],
                    "scenario_seed": episode[1],
                    "final_score": round(score, 4),
                }
            )
        print(f"[eval] steps={self.num_timesteps} ppo mean score={statistics.mean(scores):.3f}")
        self._last = self.num_timesteps

    def _on_training_start(self) -> None:
        self.evaluate()  # the untrained policy, for reference

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last >= self.every:
            self.evaluate()
        return True

    def _on_training_end(self) -> None:
        if self.num_timesteps != self._last:
            self.evaluate()


def write_csv(path: Path, rows: List[Dict[str, Any]], fields: List[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    groups: Dict[Tuple[int, str], List[float]] = {}
    for row in rows:
        groups.setdefault((row["timesteps"], row["policy"]), []).append(row["final_score"])
    return [
        {
            "timesteps": steps,
            "policy": policy,
            "episodes": len(scores),
            "mean_score": round(statistics.mean(scores), 4),
        }
        for (steps, policy), scores in sorted(groups.items())
    ]


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--scenario", action="append", default=[], help="TASK_REGISTRY id (repeatable)"
    )
    parser.add_argument(
        "--curriculum-stage",
        action="append",
        default=[],
        choices=[stage.name for stage in CURRICULUM],
        help="Add every scenario of this curriculum stage (repeatable)",
    )
    parser.add_argument("--timesteps", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument(
        "--eval-projects", type=int, default=5, help="Test-split projects per generated scenario"
    )
    parser.add_argument(
        "--n-envs",
        type=int,
        default=1,
        help="Parallel training environments (sb3 DummyVecEnv; --n-steps is per environment)",
    )
    parser.add_argument("--n-steps", type=int, default=512, help="PPO rollout length")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/ppo"))
    args = parser.parse_args(argv)
    task_ids = list(args.scenario)
    for name in args.curriculum_stage:
        task_ids += next(s.task_ids for s in CURRICULUM if s.name == name)
    args.task_ids = list(dict.fromkeys(task_ids)) or ["easy"]
    for task_id in args.task_ids:
        if task_id not in TASK_REGISTRY:
            parser.error(f"unknown scenario {task_id!r}")
    return args


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    episodes = eval_episodes(args.task_ids, args.eval_projects)
    print(f"Training on {args.task_ids}; {len(episodes)} evaluation episode(s) per point")

    baselines = baseline_rows(episodes, args.seed)
    for row in summarize(baselines):
        print(f"[baseline] {row['policy']} mean score={row['mean_score']:.3f}")

    task_ids = args.task_ids
    if args.n_envs > 1:
        # sb3's vec env exposes env_method("action_masks"), which MaskablePPO uses
        train_env = make_sb3_vec_env(
            lambda: ProjectManagerGymEnv(task_ids), n_envs=args.n_envs, seed=args.seed
        )
    else:
        train_env = ProjectManagerGymEnv(task_ids)
        train_env.reset(seed=args.seed)
    callback = EvalCallback(args.eval_every, ProjectManagerGymEnv(args.task_ids), episodes)
    model = MaskablePPO(
        "MlpPolicy",
        train_env,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
        device="cpu",
        verbose=0,
    )
    start = time.perf_counter()
    model.learn(total_timesteps=args.timesteps, callback=callback)
    elapsed = time.perf_counter() - start

    model.save(args.output_dir / "model.zip")
    rows = baselines + callback.rows
    write_csv(args.output_dir / "eval_scores.csv", rows, FIELDS)
    write_csv(
        args.output_dir / "summary.csv",
        summarize(rows),
        ["timesteps", "policy", "episodes", "mean_score"],
    )
    print(
        f"Trained {model.num_timesteps} steps in {elapsed:.0f}s (including evaluation); "
        f"results in {args.output_dir}"
    )


if __name__ == "__main__":
    main()
