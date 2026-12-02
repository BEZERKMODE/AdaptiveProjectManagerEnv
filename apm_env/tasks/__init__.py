"""Task definitions for the Adaptive Project Manager Environment."""

from typing import Any, List

from .easy import get_easy_task
from .hard import get_hard_task
from .medium import get_medium_task
from .validation import validate_scenario

TASK_REGISTRY = {
    "easy": get_easy_task,
    "small_web_launch": get_easy_task,
    "medium": get_medium_task,
    "startup_mvp_crunch": get_medium_task,
    "hard": get_hard_task,
    "enterprise_migration_crisis": get_hard_task,
}


class UnknownTaskError(ValueError):
    """reset() was given a task_id that is not in TASK_REGISTRY.

    A ValueError, so existing callers keep working; the server turns it into a
    4xx response instead of a 500.
    """

    def __init__(self, task_id: Any) -> None:
        self.task_id = task_id
        self.available: List[str] = list(TASK_REGISTRY)
        super().__init__(f"Unknown task_id {task_id!r}. Available: {', '.join(self.available)}")


__all__ = [
    "TASK_REGISTRY",
    "UnknownTaskError",
    "get_easy_task",
    "get_medium_task",
    "get_hard_task",
    "validate_scenario",
]
