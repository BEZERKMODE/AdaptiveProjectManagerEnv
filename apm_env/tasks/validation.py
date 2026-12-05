"""
Validation for scenario (task) configurations.

A scenario config is the dict returned by a ``get_*_task()`` function. Tasks
added later by ``add_task`` events are validated together with the initial
tasks, so a duplicate or dangling ID or a dependency cycle anywhere in the
scenario is caught at reset time instead of silently corrupting an episode.
Scheduled events are checked against the event types the environment handles
(EVENT_TYPES) and their fields (including an optional ``risk_id`` linking the
event to one of the scenario's risks, see tasks/risks.py), the optional
``sim_config`` overrides against SimConfig (tasks/sim_config.py), and the
optional ``stakeholders`` against the scenario's tasks.
"""

from collections import Counter
from typing import Any, Callable, Dict, Iterable, List, Optional

from pydantic import BaseModel, ValidationError

from .sim_config import SimConfig

# Scheduled event types the environment handles (server/engine/events.py
# EVENT_HANDLERS has one handler per type).
EVENT_TYPES = ("employee_unavailable", "task_effort_increase", "add_task", "burnout_check")


def _as_dict(item: Any) -> Dict[str, Any]:
    return item.model_dump() if isinstance(item, BaseModel) else dict(item)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_skill_list(value: Any) -> bool:
    """A non-empty list (or tuple) of non-empty strings."""
    return (
        isinstance(value, (list, tuple))
        and len(value) > 0
        and all(isinstance(s, str) and s for s in value)
    )


def _event_field_errors(event: Dict[str, Any]) -> List[str]:
    """
    Problems with the type-specific fields of one scheduled event.

    Whether referenced employees and tasks exist is checked separately.
    """
    event_type = event.get("type")
    problems: List[str] = []

    def require(
        field: str, ok: Callable[[Any], bool], expected: str, optional: bool = False
    ) -> None:
        if field not in event:
            if not optional:
                problems.append(f"is missing '{field}' ({expected})")
        elif not ok(event[field]):
            problems.append(f"has invalid '{field}' {event[field]!r} (expected {expected})")

    if event_type == "employee_unavailable":
        require("employee_id", lambda v: isinstance(v, str), "an employee id")
        require("duration", _is_positive_int, "a positive whole number of days")
    elif event_type == "task_effort_increase":
        require("task_id", lambda v: isinstance(v, str), "a task id")
        require("effort_increase", lambda v: _is_number(v) and v > 0, "a positive number")
    elif event_type == "add_task":
        require("task", lambda v: isinstance(v, (dict, BaseModel)), "a task")
    elif event_type == "burnout_check":
        require("threshold", lambda v: _is_number(v) and 0 <= v <= 1, "a number from 0 to 1")
        require(
            "productivity_penalty",
            lambda v: _is_number(v) and 0 <= v <= 1,
            "a productivity multiplier from 0 to 1",
        )
        require("affected_skills", _is_skill_list, "a non-empty list of skills")
        require("duration", _is_positive_int, "a positive whole number of days", optional=True)
    # Every event may carry its own message; without one the handler reports a default.
    require("message", lambda v: isinstance(v, str), "a string", optional=True)
    # Every event may name the risk it belongs to (tasks/risks.py).
    require("risk_id", lambda v: isinstance(v, str), "a risk id", optional=True)
    return problems


def _sim_config_errors(sim_config: Any) -> List[str]:
    """Problems with a scenario's sim_config overrides, one per line."""
    try:
        SimConfig.overrides(sim_config)
    except ValidationError as exc:
        problems = []
        for error in exc.errors():
            where = ".".join(str(part) for part in error["loc"])
            prefix = f"sim_config.{where}" if where else "sim_config"
            problems.append(f"{prefix}: {error['msg']}")
        return problems
    return []


def _dependency_cycles(tasks_by_id: Dict[str, Dict[str, Any]]) -> List[List[str]]:
    """
    Dependency cycles among the tasks, each as a closed path of task IDs.

    Each cycle is reported once; dependencies on unknown tasks are ignored
    (they are reported separately).
    """
    cycles: List[List[str]] = []
    state: Dict[str, str] = {}  # task id -> "visiting" | "done"

    def visit(task_id: str, path: List[str]) -> None:
        state[task_id] = "visiting"
        path.append(task_id)
        for dep in tasks_by_id[task_id].get("dependencies", []):
            if dep not in tasks_by_id:
                continue
            if state.get(dep) == "visiting":
                cycles.append(path[path.index(dep) :] + [dep])
            elif dep not in state:
                visit(dep, path)
        path.pop()
        state[task_id] = "done"

    for task_id in tasks_by_id:
        if task_id not in state:
            visit(task_id, [])
    return cycles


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
    risks = [_as_dict(r) for r in config.get("risks", [])]

    tasks = [_as_dict(t) for t in config.get("tasks", [])]
    tasks += [
        _as_dict(e["task"])
        for e in events
        if e.get("type") == "add_task" and isinstance(e.get("task"), (dict, BaseModel))
    ]

    errors: List[str] = []

    # The contractor's skills, if the scenario sets them
    if "contractor_skills" in config and not _is_skill_list(config["contractor_skills"]):
        errors.append(
            f"contractor_skills must be a non-empty list of skills, "
            f"not {config['contractor_skills']!r}"
        )

    # Tuning overrides, if the scenario sets any
    if "sim_config" in config:
        errors.extend(_sim_config_errors(config["sim_config"]))

    # Unique task IDs (including tasks added by events)
    for task_id, count in Counter(t["id"] for t in tasks).items():
        if count > 1:
            errors.append(f"task id '{task_id}' is used by {count} tasks")

    # Unique employee IDs: lookups by id would silently ignore the repeat
    for employee_id, count in Counter(e["id"] for e in employees).items():
        if count > 1:
            errors.append(f"employee id '{employee_id}' is used by {count} employees")

    # Unique risk IDs: events link to risks by id
    for risk_id, count in Counter(r.get("id") for r in risks).items():
        if count > 1:
            errors.append(f"risk id '{risk_id}' is used by {count} risks")
    risks_by_id = {r.get("id"): r for r in risks}

    # Proficiency levels: for the employee's own skills, from 0 to 1
    for employee in employees:
        levels = employee.get("skill_levels") or {}
        if not isinstance(levels, dict):
            errors.append(f"employee '{employee['id']}' has skill_levels that are not a mapping")
            continue
        for skill, level in levels.items():
            if skill not in employee.get("skills", []):
                errors.append(
                    f"employee '{employee['id']}' has a level for skill '{skill}', "
                    "which is not one of their skills"
                )
            if not _is_number(level) or not 0 <= level <= 1:
                errors.append(
                    f"employee '{employee['id']}' has skill level {level!r} for '{skill}' "
                    "(expected a number from 0 to 1)"
                )

    tasks_by_id = {t["id"]: t for t in tasks}
    employee_ids = {e["id"] for e in employees}
    if "contractor_skills" in config:
        contractor_skills = config["contractor_skills"]
        if not _is_skill_list(contractor_skills):
            contractor_skills = []  # Reported above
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

    # Stakeholders, if the scenario defines them: unique ids, positive
    # influence, and positive weights over known tasks
    stakeholders = config.get("stakeholders")
    if stakeholders is not None:
        if not isinstance(stakeholders, list):
            errors.append("stakeholders must be a list")
            stakeholders = []
        entries = [_as_dict(s) for s in stakeholders if isinstance(s, (dict, BaseModel))]
        if len(entries) != len(stakeholders):
            errors.append("every stakeholder must be a mapping")
        for stakeholder_id, count in Counter(s.get("id") for s in entries).items():
            if count > 1:
                errors.append(f"stakeholder id '{stakeholder_id}' is used by {count} stakeholders")
        for stakeholder in entries:
            label = f"stakeholder '{stakeholder.get('id')}'"
            if not isinstance(stakeholder.get("id"), str) or not stakeholder.get("id"):
                errors.append(f"{label} needs a non-empty string id")
            influence = stakeholder.get("influence", 1.0)
            if not _is_number(influence) or influence <= 0:
                errors.append(f"{label} has influence {influence!r} (expected a positive number)")
            weights = stakeholder.get("tasks")
            if not isinstance(weights, dict) or not weights:
                errors.append(f"{label} needs a non-empty mapping of task ids to weights")
                continue
            for task_id, weight in weights.items():
                if task_id not in tasks_by_id:
                    errors.append(f"{label} weights unknown task '{task_id}'")
                if not _is_number(weight) or weight <= 0:
                    errors.append(
                        f"{label} has weight {weight!r} for '{task_id}' (expected a positive number)"
                    )
            satisfaction = stakeholder.get("satisfaction", 1.0)
            if not _is_number(satisfaction) or not 0 <= satisfaction <= 1:
                errors.append(f"{label} has satisfaction {satisfaction!r} (expected 0 to 1)")

    # No dependency cycles (they would block their tasks forever)
    for cycle in _dependency_cycles(tasks_by_id):
        errors.append("dependency cycle: " + " -> ".join(cycle))

    for event in events:
        day = event.get("day")
        event_type: Optional[str] = event.get("type")
        label = f"{event_type or '<untyped>'} event on day {day}"

        # Working days are 1..total_days; a day-d event fires at the start of day d.
        if not isinstance(day, int) or not 1 <= day <= total_days:
            errors.append(f"{label} is outside the project timeline (days 1..{total_days})")

        # Only event types the environment handles, with the fields they need
        if event_type not in EVENT_TYPES:
            errors.append(f"{label} has unknown type (known types: {', '.join(EVENT_TYPES)})")
        errors.extend(f"{label} {problem}" for problem in _event_field_errors(event))

        if isinstance(event.get("employee_id"), str) and event["employee_id"] not in employee_ids:
            errors.append(f"{label} refers to unknown employee '{event['employee_id']}'")

        if isinstance(event.get("task_id"), str) and event["task_id"] not in tasks_by_id:
            errors.append(f"{label} refers to unknown task '{event['task_id']}'")

        # An explicitly linked risk must exist and be due by the event's day
        if isinstance(event.get("risk_id"), str):
            risk = risks_by_id.get(event["risk_id"])
            trigger_day = risk.get("trigger_day") if risk is not None else None
            if risk is None:
                errors.append(f"{label} refers to unknown risk '{event['risk_id']}'")
            elif trigger_day is None:
                errors.append(
                    f"{label} refers to risk '{event['risk_id']}', which has no trigger_day"
                )
            elif isinstance(day, int) and day < trigger_day:
                errors.append(
                    f"{label} is linked to risk '{event['risk_id']}', "
                    f"which is not due until day {trigger_day}"
                )

    if errors:
        raise ValueError(f"Invalid scenario '{name}':\n  - " + "\n  - ".join(errors))
