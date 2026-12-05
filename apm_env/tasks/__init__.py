"""Task definitions for the Adaptive Project Manager Environment."""

from typing import Any, Callable, Dict, List

from .easy import get_easy_task
from .generator import GeneratedTask, generate_scenario, is_seeded
from .hard import get_hard_task
from .loader import load_scenario
from .medium import get_medium_task
from .validation import validate_scenario


def _scenario_file(name: str) -> Callable[[], Dict[str, Any]]:
    """The loader of tasks/scenarios/<name>.yaml (one function per scenario)."""

    def load() -> Dict[str, Any]:
        return load_scenario(name)

    load.__name__ = f"get_{name}_task"
    load.__doc__ = f"Load the scenario in tasks/scenarios/{name}.yaml."
    return load


# Hand-authored scenarios added after the original three (plan #108-#111),
# loaded straight from their YAML files.
get_mobile_app_launch_task = _scenario_file("mobile_app_launch")
get_data_platform_migration_task = _scenario_file("data_platform_migration")
get_security_incident_response_task = _scenario_file("security_incident_response")
get_open_source_release_task = _scenario_file("open_source_release")

# Generated scenarios (tasks/generator.py), one entry per difficulty; reset()
# passes its seed to them. "generated" is an alias of the medium difficulty.
_GENERATED = {
    difficulty: GeneratedTask(difficulty) for difficulty in ("easy", "medium", "hard", "expert")
}

TASK_REGISTRY: Dict[str, Callable[..., Dict[str, Any]]] = {
    "easy": get_easy_task,
    "small_web_launch": get_easy_task,
    "medium": get_medium_task,
    "startup_mvp_crunch": get_medium_task,
    "hard": get_hard_task,
    "enterprise_migration_crisis": get_hard_task,
    "mobile_app_launch": get_mobile_app_launch_task,
    "mobile": get_mobile_app_launch_task,
    "data_platform_migration": get_data_platform_migration_task,
    "data_migration": get_data_platform_migration_task,
    "security_incident_response": get_security_incident_response_task,
    "incident_response": get_security_incident_response_task,
    "open_source_release": get_open_source_release_task,
    "oss_release": get_open_source_release_task,
    "generated_easy": _GENERATED["easy"],
    "generated_medium": _GENERATED["medium"],
    "generated": _GENERATED["medium"],
    "generated_hard": _GENERATED["hard"],
    "generated_expert": _GENERATED["expert"],
}


# Canonical ids of the hand-authored (YAML) scenarios, in the order the docs
# and the baseline tables list them.
SHIPPED_SCENARIOS = (
    "easy",
    "medium",
    "hard",
    "mobile_app_launch",
    "data_platform_migration",
    "security_incident_response",
    "open_source_release",
)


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
    "SHIPPED_SCENARIOS",
    "TASK_REGISTRY",
    "GeneratedTask",
    "UnknownTaskError",
    "generate_scenario",
    "is_seeded",
    "get_easy_task",
    "get_medium_task",
    "get_hard_task",
    "get_mobile_app_launch_task",
    "get_data_platform_migration_task",
    "get_security_incident_response_task",
    "get_open_source_release_task",
    "validate_scenario",
]
