"""A policy that never acts: a floor for every scenario's score."""

from ..models import ProjectAction, ProjectObservation
from .base import Policy


class IdlePolicy(Policy):
    """Never assigns anyone and never uses a contingency action."""

    name = "idle"

    def act(self, observation: ProjectObservation) -> ProjectAction:
        return ProjectAction()
