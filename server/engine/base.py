"""Shared state declaration for the simulation engine mixins."""

import random
from typing import Any, Dict, Iterable, List, Optional, TypeVar

try:
    from ...models import EmployeeState, ProjectState, TaskState
except ImportError:
    from models import EmployeeState, ProjectState, TaskState

_Item = TypeVar("_Item", TaskState, EmployeeState)


def index_by_id(items: Iterable[_Item]) -> Dict[str, _Item]:
    """
    Map each item's id to the item.

    If an id repeats, the first item wins, as with a linear search. The
    index is a snapshot: rebuild it after tasks or employees are added.
    """
    index: Dict[str, _Item] = {}
    for item in items:
        index.setdefault(item.id, item)
    return index


class EngineState:
    """
    The episode state every engine mixin works on.

    AdaptiveProjectManagerEnv (server/environment.py) initializes these
    attributes and defines the tuning constants (BURNOUT_WORK_RATE, ...; the
    SimConfig fields, tasks/sim_config.py) the mixins read through ``self``,
    so a constant overridden on the class or an instance (as a scenario's
    sim_config does) applies everywhere. The annotations here only document the
    shared state; they assign nothing.
    """

    _project_state: Optional[ProjectState]
    _task_config: Dict[str, Any]
    _rng: Optional[random.Random]
    _messages: List[str]
    _cumulative_reward: float
    _done: bool
    # Scheduled bug tasks from technical debt: {"trigger_day", "task"}
    _pending_bugs: List[Dict[str, Any]]
    # Temporary productivity penalties: {"employee_id", "factor", "until_day"}
    _productivity_penalties: List[Dict[str, Any]]

    def _tasks_by_id(self) -> Dict[str, TaskState]:
        """Index of the current tasks by id (see index_by_id)."""
        return index_by_id(self._project_state.tasks)

    def _employees_by_id(self) -> Dict[str, EmployeeState]:
        """Index of the current employees by id (see index_by_id)."""
        return index_by_id(self._project_state.employees)
