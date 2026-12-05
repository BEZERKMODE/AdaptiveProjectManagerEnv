"""
A curriculum over the scenarios, from easy to expert (plan #112).

CURRICULUM lists every hand-authored scenario and every generator preset in
four stages of increasing difficulty: train on a stage until the agent does
well, then move to the next. Within a stage the scenarios are ordered by the
heuristic policy's score, highest first (a generated preset by its mean over
projects).

Difficulty is measured, not just labelled: tests/test_curriculum.py checks
that the heuristic's mean score is non-increasing from stage to stage (each
generated preset averaged over held-out projects). It is not monotone entry
by entry across stages: the generated presets have no designed traps (a team
whose skills cover every task, no single points of failure), so
generated_hard is easier for the heuristic than the hand-authored medium-tier
scenarios. Each stage as a whole is harder than the one before.

    from apm_env.tasks.curriculum import CURRICULUM, curriculum_task_ids
    for stage in CURRICULUM:
        for task_id in stage.task_ids:
            ...  # train on task_id (a generated one with many seeds)

``scripts/evaluate.py --curriculum`` evaluates policies along it.
"""

from dataclasses import dataclass
from typing import List, Tuple


@dataclass(frozen=True)
class CurriculumStage:
    """One difficulty level of the curriculum."""

    name: str
    #: TASK_REGISTRY ids (canonical, no aliases), easiest first.
    task_ids: Tuple[str, ...]


CURRICULUM: Tuple[CurriculumStage, ...] = (
    CurriculumStage("easy", ("open_source_release", "easy", "generated_easy")),
    CurriculumStage(
        "medium",
        ("generated_medium", "medium", "security_incident_response", "mobile_app_launch"),
    ),
    CurriculumStage("hard", ("generated_hard", "data_platform_migration", "hard")),
    CurriculumStage("expert", ("generated_expert",)),
)


def curriculum_task_ids() -> List[str]:
    """Every task id of the curriculum, in order (easy first)."""
    return [task_id for stage in CURRICULUM for task_id in stage.task_ids]


def stage_of(task_id: str) -> str:
    """The name of the stage ``task_id`` is in."""
    for stage in CURRICULUM:
        if task_id in stage.task_ids:
            return stage.name
    raise ValueError(f"{task_id!r} is not in the curriculum")
