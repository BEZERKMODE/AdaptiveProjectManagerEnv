"""
Episode trajectories as JSONL, for replays and datasets.

One file per episode, one JSON object per line (schema in
docs/TRAJECTORIES.md):

    {"type": "start", "schema_version": 1, "task_id": ..., "policy": ..., "seed": ...,
     "scoring_version": ..., "observation": {...}}
    {"type": "step", "step": 1, "observation": {...}, "action": {...}, "reward": ...,
     "raw_reward": ..., "reward_breakdown": {...}, "done": false, "info": {...}}
    ...
    {"type": "end", "steps": ..., "episode_return": ..., "final_score": ...,
     "observation": {...}}

A step's observation is the one the action was chosen from; the episode's
last observation is in the end record. Observations are compact: the reward
fields (stored on the step record) and metadata are left out, and JSON is
written without spaces. Every other field is kept, including those at their
default values: some models' validators depend on which fields are set (e.g.
EmployeeState.base_productivity), so dropping defaults wouldn't round-trip.
"""

import json
from pathlib import Path
from types import TracebackType
from typing import IO, Any, Dict, List, Optional, Type

from .models import ProjectAction, ProjectObservation

SCHEMA_VERSION = 1

# Observation fields a step record stores itself (or that only repeat
# per-episode facts), left out of the compact observation.
_OBSERVATION_EXCLUDE = {
    "metadata",
    "reward",
    "raw_reward",
    "reward_breakdown",
    "done",
    "final_score",
    "scoring_version",
}


def compact_observation(observation: ProjectObservation) -> Dict[str, Any]:
    """The observation as a JSON-ready dict, without the reward fields and metadata."""
    return observation.model_dump(mode="json", exclude=_OBSERVATION_EXCLUDE)


def action_record(action: ProjectAction) -> Dict[str, Any]:
    """The action as a JSON-ready dict (ProjectAction.model_validate() reads it back)."""
    return action.model_dump(mode="json", exclude={"metadata"})


class TrajectoryWriter:
    """
    Writes one episode to a JSONL file.

        with TrajectoryWriter(path) as writer:
            writer.start(task_id, policy="heuristic", seed=None, observation=obs)
            ...
            writer.step(obs_before, action, obs_after)
            ...
            writer.end(final_obs, final_score)
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file: IO[str] = self.path.open("w", encoding="utf-8")
        self.steps = 0
        self.episode_return = 0.0

    def _write(self, record: Dict[str, Any]) -> None:
        self._file.write(json.dumps(record, separators=(",", ":")) + "\n")

    def start(
        self,
        task_id: str,
        policy: str,
        seed: Optional[int],
        observation: ProjectObservation,
    ) -> None:
        self._write(
            {
                "type": "start",
                "schema_version": SCHEMA_VERSION,
                "task_id": task_id,
                "policy": policy,
                "seed": seed,
                "scoring_version": observation.scoring_version,
                "observation": compact_observation(observation),
            }
        )

    def step(
        self,
        observation: ProjectObservation,
        action: ProjectAction,
        result: ProjectObservation,
        info: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Record ``action``, chosen from ``observation``, and the step's ``result``."""
        self.steps += 1
        reward = result.reward or 0.0
        self.episode_return += reward
        record: Dict[str, Any] = {
            "type": "step",
            "step": self.steps,
            "observation": compact_observation(observation),
            "action": action_record(action),
            "reward": reward,
            "raw_reward": result.raw_reward,
            "reward_breakdown": dict(result.reward_breakdown),
            "done": result.done,
        }
        if info:
            record["info"] = info
        self._write(record)

    def end(self, observation: ProjectObservation, final_score: Optional[float]) -> None:
        self._write(
            {
                "type": "end",
                "steps": self.steps,
                "episode_return": self.episode_return,
                "final_score": final_score,
                "observation": compact_observation(observation),
            }
        )

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> "TrajectoryWriter":
        return self

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc: Optional[BaseException],
        tb: Optional[TracebackType],
    ) -> None:
        self.close()


def read_trajectory(path: Path) -> List[Dict[str, Any]]:
    """The records of a trajectory file, in order."""
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def trajectory_filename(*parts: object) -> str:
    """A file name from parts such as policy, task and seed: safe characters only."""
    text = "_".join(str(p) for p in parts if p is not None)
    return "".join(c if c.isalnum() or c in "-._" else "-" for c in text) + ".jsonl"
