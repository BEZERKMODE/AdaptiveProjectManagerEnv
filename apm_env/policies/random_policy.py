"""A seeded random policy over valid-shaped actions."""

import random
from typing import Optional

from ..models import Assignment, ProjectAction, ProjectObservation
from .base import CONTINGENCIES, Policy


class RandomPolicy(Policy):
    """
    Random actions that are at least well-formed.

    Each available employee is assigned to a random workable task (not done,
    cancelled, deferred or blocked, with its dependencies done) with
    probability 0.7, otherwise left alone; the contingency is "none" 80% of
    the time and a random other one otherwise; on 10% of days a random task
    is escalated.

    reset(seed) reseeds the generator; reset() without a seed reuses the seed
    given to the constructor, so every episode replays the same choices.
    """

    name = "random"
    deterministic = False

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed
        self.rng = random.Random(seed)

    def reset(self, seed: Optional[int] = None) -> None:
        self.rng = random.Random(self.seed if seed is None else seed)

    def act(self, observation: ProjectObservation) -> ProjectAction:
        rng = self.rng
        done = {t.id for t in observation.tasks if t.status == "done"}
        workable = [
            t.id
            for t in observation.tasks
            if t.status in ("todo", "in_progress") and all(d in done for d in t.dependencies)
        ]
        assignments = []
        for emp in observation.employees:
            if emp.available and workable and rng.random() < 0.7:
                assignments.append(Assignment(employee_id=emp.id, task_id=rng.choice(workable)))
        contingency = "none" if rng.random() < 0.8 else rng.choice(CONTINGENCIES[1:])
        reprioritized = [rng.choice(observation.tasks).id] if rng.random() < 0.1 else []
        return ProjectAction(
            assignments=assignments,
            reprioritized_tasks=reprioritized,
            contingency_action=contingency,
        )
