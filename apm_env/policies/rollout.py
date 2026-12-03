"""Play a policy through one in-process episode."""

from dataclasses import dataclass
from typing import Optional

from ..server.environment import AdaptiveProjectManagerEnv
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


def run_episode(policy: Policy, task_id: str, seed: Optional[int] = None) -> EpisodeOutcome:
    """
    Reset ``policy`` with ``seed`` and play ``task_id`` to the end in-process.

    The seed goes to the policy only: every scenario uses its own fixed seed
    (AdaptiveProjectManagerEnv.reset ignores one), so for a deterministic
    policy every seed gives the same episode.
    """
    env = AdaptiveProjectManagerEnv()
    obs = env.reset(task_id=task_id)
    policy.reset(seed)
    steps = 0
    episode_return = 0.0
    while not obs.done:
        obs = env.step(policy.act(obs))
        steps += 1
        episode_return += obs.reward or 0.0
    return EpisodeOutcome(
        policy=policy.name,
        task_id=task_id,
        seed=seed,
        final_score=obs.final_score if obs.final_score is not None else 0.0,
        steps=steps,
        episode_return=episode_return,
        scoring_version=obs.scoring_version,
    )
