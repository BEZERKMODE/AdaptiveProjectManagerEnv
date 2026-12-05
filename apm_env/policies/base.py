"""The interface every policy implements."""

from abc import ABC, abstractmethod
from typing import Literal, Optional, Tuple

from ..models import ProjectAction, ProjectObservation

# ProjectAction.contingency_action's values, "none" first.
Contingency = Literal[
    "none",
    "request_overtime",
    "hire_contractor",
    "defer_low_priority_work",
    "request_emergency_funding",
]
CONTINGENCIES: Tuple[Contingency, ...] = (
    "none",
    "request_overtime",
    "hire_contractor",
    "defer_low_priority_work",
    "request_emergency_funding",
)


class Policy(ABC):
    """
    Chooses each day's action from the observation.

    Call reset() at the start of every episode, then act() once per step.
    A policy with randomness takes a seed in reset(), so the same seed
    replays the same episode.
    """

    #: Short name used in result tables and on the command line.
    name: str = "policy"
    #: Whether act() depends only on the observation (the seed changes nothing).
    deterministic: bool = True

    def reset(self, seed: Optional[int] = None) -> None:
        """Prepare for a new episode (stateless policies do nothing)."""

    @abstractmethod
    def act(self, observation: ProjectObservation) -> ProjectAction:
        """The action to take after seeing ``observation``."""
