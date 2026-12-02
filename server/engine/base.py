"""Shared state declaration for the simulation engine mixins."""

import random
from typing import Any, Dict, List, Optional

try:
    from ...models import ProjectState
except ImportError:
    from models import ProjectState


class EngineState:
    """
    The episode state every engine mixin works on.

    AdaptiveProjectManagerEnv (server/environment.py) initializes these
    attributes and defines the tuning constants (BURNOUT_WORK_RATE, ...) the
    mixins read through ``self``, so a constant overridden on the class or an
    instance applies everywhere. The annotations here only document the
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
