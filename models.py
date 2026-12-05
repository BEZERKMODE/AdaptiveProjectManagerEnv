"""Backward-compatibility shim: the data models live in ``apm_env.models``.

Kept so ``from models import ProjectAction`` keeps working when running from a
checkout of this repository. New code should import from ``apm_env`` (or
``apm_env.models``).
"""

from apm_env.models import (
    RESOLVED_TASK_STATUSES,
    Assignment,
    EmployeeState,
    ProjectAction,
    ProjectObservation,
    ProjectState,
    RiskState,
    TaskState,
)

__all__ = [
    "RESOLVED_TASK_STATUSES",
    "Assignment",
    "EmployeeState",
    "ProjectAction",
    "ProjectObservation",
    "ProjectState",
    "RiskState",
    "TaskState",
]
