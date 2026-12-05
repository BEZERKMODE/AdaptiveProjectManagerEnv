"""Play a policy through one in-process episode."""

from dataclasses import dataclass
from typing import Optional

from ..server.environment import AdaptiveProjectManagerEnv
from ..trajectories import TrajectoryWriter
from .base import Policy


@dataclass
class EpisodeOutcome:
    """How one episode went."""

    policy: str
    task_id: str
    seed: Optional[int]
    final_score: float
    steps: int
    episode_return: float  # sum of the (scaled) step rewards
    scoring_version: Optional[str]
    # Which generated scenario was played (tasks/generator.py); None for a
    # fixed scenario, or a generated one played with the default seed 0.
    scenario_seed: Optional[int] = None


def run_episode(
    policy: Policy,
    task_id: str,
    seed: Optional[int] = None,
    trajectory: Optional[TrajectoryWriter] = None,
    scenario_seed: Optional[int] = None,
) -> EpisodeOutcome:
    """
    Reset ``policy`` with ``seed`` and play ``task_id`` to the end in-process.

    ``seed`` goes to the policy only. A fixed scenario uses its own seed, so
    for a deterministic policy every seed gives the same episode. A generated
    scenario ("generated", "generated_easy", ...) is picked by
    ``scenario_seed``, which goes to the environment's reset() (scenario 0
    when None); pass it only for generated scenarios, since a fixed scenario
    warns that it ignores a seed. With ``trajectory``, every step and the
    final score are recorded there (see apm_env.trajectories).
    """
    env = AdaptiveProjectManagerEnv()
    if scenario_seed is None:
        obs = env.reset(task_id=task_id)
    else:
        obs = env.reset(task_id=task_id, seed=scenario_seed)
    policy.reset(seed)
    if trajectory is not None:
        trajectory.start(task_id, policy=policy.name, seed=seed, observation=obs)
    steps = 0
    episode_return = 0.0
    while not obs.done:
        action = policy.act(obs)
        result = env.step(action)
        if trajectory is not None:
            trajectory.step(obs, action, result)
        obs = result
        steps += 1
        episode_return += obs.reward or 0.0
    if trajectory is not None:
        trajectory.end(obs, obs.final_score)
    return EpisodeOutcome(
        policy=policy.name,
        task_id=task_id,
        seed=seed,
        final_score=obs.final_score if obs.final_score is not None else 0.0,
        steps=steps,
        episode_return=episode_return,
        scoring_version=obs.scoring_version,
        scenario_seed=scenario_seed,
    )
