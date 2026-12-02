"""
Validation for scenario (task) configurations.

A scenario config is the dict returned by a ``get_*_task()`` function. Tasks
added later by ``add_task`` events are validated together with the initial
tasks, so a duplicate or dangling ID anywhere in the scenario is caught at
reset time instead of silently corrupting an episode.
"""

from collections import Counter
from typing import Any, Dict, Iterable, List

from pydantic import BaseModel


def _as_dict(item: Any) -> Dict[str, Any]:
    return item.model_dump() if isinstance(item, BaseModel) else dict(item)


def validate_scenario(config: Dict[str, Any], contractor_skills: Iterable[str] = ()) -> None:
    """
    Check a scenario config for internal consistency.

    Args:
        config: Scenario config (``tasks``, ``employees``, ``total_days``,
            ``scheduled_events``, ...).
        contractor_skills: Default skills of the contractor the agent can
            hire, used when the config has no ``contractor_skills`` key (the
            environment passes its CONTRACTOR_SKILLS). A task's required skill
            may be held by the contractor alone.

    Raises:
        ValueError: listing every problem found, if the config is invalid.
    """
    name = config.get("task_id") or config.get("name") or "<unnamed>"
    total_days = config["total_days"]
    events = [_as_dict(e) for e in config.get("scheduled_events", [])]
    employees = [_as_dict(e) for e in config.get("employees", [])]

    tasks = [_as_dict(t) for t in config.get("tasks", [])]
    tasks += [_as_dict(e["task"]) for e in events if e.get("type") == "add_task" and "task" in e]

    errors: List[str] = []

    # Unique task IDs (including tasks added by events)
    for task_id, count in Counter(t["id"] for t in tasks).items():
        if count > 1:
            errors.append(f"task id '{task_id}' is used by {count} tasks")

    tasks_by_id = {t["id"]: t for t in tasks}
    employee_ids = {e["id"] for e in employees}
    contractor_skills = config.get("contractor_skills", contractor_skills)
    skills = {s for e in employees for s in e.get("skills", [])} | set(contractor_skills)

    for task in tasks:
        task_id = task["id"]

        # Dependencies must exist
        for dep in task.get("dependencies", []):
            if dep not in tasks_by_id:
                errors.append(f"task '{task_id}' depends on unknown task '{dep}'")

        # Someone must be able to do the work
        skill = task.get("required_skill")
        if skill not in skills:
            errors.append(
                f"task '{task_id}' requires skill '{skill}', which no employee or contractor has"
            )

        # Buy-vs-build alternatives must point at each other
        other_id = task.get("mutually_exclusive_with")
        if other_id is not None:
            other = tasks_by_id.get(other_id)
            if other is None:
                errors.append(
                    f"task '{task_id}' is mutually exclusive with unknown task '{other_id}'"
                )
            elif other.get("mutually_exclusive_with") != task_id:
                errors.append(
                    f"task '{task_id}' is mutually exclusive with '{other_id}', "
                    f"but '{other_id}' is not mutually exclusive with '{task_id}'"
                )

    for event in events:
        day = event.get("day")
        label = f"{event.get('type', '<untyped>')} event on day {day}"

        # The first step moves the project to day 2, so day-1 events would never fire.
        if not isinstance(day, int) or not 2 <= day <= total_days:
            errors.append(f"{label} is outside the project timeline (days 2..{total_days})")

        if "employee_id" in event and event["employee_id"] not in employee_ids:
            errors.append(f"{label} refers to unknown employee '{event['employee_id']}'")

        if "task_id" in event and event["task_id"] not in tasks_by_id:
            errors.append(f"{label} refers to unknown task '{event['task_id']}'")

    if errors:
        raise ValueError(f"Invalid scenario '{name}':\n  - " + "\n  - ".join(errors))
