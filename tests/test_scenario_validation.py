"""Tests for scenario config validation."""

import pytest

from apm_env.models import EmployeeState, TaskState
from apm_env.server.environment import AdaptiveProjectManagerEnv
from apm_env.tasks import TASK_REGISTRY, get_hard_task, validate_scenario

CONTRACTOR_SKILLS = AdaptiveProjectManagerEnv.CONTRACTOR_SKILLS


def _config(tasks=None, employees=None, events=None, total_days=10):
    return {
        "task_id": "test",
        "total_days": total_days,
        "tasks": tasks
        if tasks is not None
        else [
            TaskState(id="t1", required_skill="backend", original_effort=1, remaining_effort=1),
            TaskState(
                id="t2",
                required_skill="backend",
                original_effort=1,
                remaining_effort=1,
                dependencies=["t1"],
            ),
        ],
        "employees": employees
        if employees is not None
        else [EmployeeState(id="e1", skills=["backend", "qa"])],
        "scheduled_events": events or [],
    }


def _task(task_id, **kwargs):
    kwargs.setdefault("required_skill", "backend")
    return TaskState(id=task_id, original_effort=1, remaining_effort=1, **kwargs)


def _errors(config):
    with pytest.raises(ValueError) as exc_info:
        validate_scenario(config, contractor_skills=CONTRACTOR_SKILLS)
    return str(exc_info.value)


@pytest.mark.parametrize("task_id", ["easy", "medium", "hard"])
def test_shipped_scenarios_are_valid(task_id):
    validate_scenario(TASK_REGISTRY[task_id](), contractor_skills=CONTRACTOR_SKILLS)


def test_valid_minimal_config():
    validate_scenario(_config(), contractor_skills=CONTRACTOR_SKILLS)


def test_duplicate_task_id_added_by_event():
    """The original hard-scenario bug: an added task reusing a static task's ID."""
    config = get_hard_task()
    added = next(e for e in config["scheduled_events"] if e["type"] == "add_task")
    added["task"]["id"] = "task_15"

    message = _errors(config)
    assert "Invalid scenario 'hard'" in message
    assert "task id 'task_15' is used by 2 tasks" in message


def test_duplicate_employee_id():
    employees = [
        EmployeeState(id="e1", skills=["backend"]),
        EmployeeState(id="e1", skills=["qa"]),
    ]
    assert "employee id 'e1' is used by 2 employees" in _errors(_config(employees=employees))


def test_unknown_dependency():
    config = _config(tasks=[_task("t1", dependencies=["t9"])])
    assert "task 't1' depends on unknown task 't9'" in _errors(config)


def test_dependency_on_task_added_by_event_is_allowed():
    event = {"day": 3, "type": "add_task", "task": _task("t9").model_dump(), "message": ""}
    config = _config(tasks=[_task("t1", dependencies=["t9"])], events=[event])
    validate_scenario(config, contractor_skills=CONTRACTOR_SKILLS)


def test_required_skill_nobody_has():
    config = _config(tasks=[_task("t1", required_skill="cobol")])
    assert "task 't1' requires skill 'cobol'" in _errors(config)


def test_required_skill_held_only_by_contractor_is_allowed():
    config = _config(tasks=[_task("t1", required_skill="frontend")])
    validate_scenario(config, contractor_skills=CONTRACTOR_SKILLS)
    with pytest.raises(ValueError, match="requires skill 'frontend'"):
        validate_scenario(config)


def test_skill_of_task_added_by_event_is_checked():
    event = {
        "day": 3,
        "type": "add_task",
        "task": _task("t9", required_skill="cobol").model_dump(),
        "message": "",
    }
    assert "task 't9' requires skill 'cobol'" in _errors(_config(events=[event]))


def test_mutually_exclusive_pair_must_be_symmetric():
    config = _config(tasks=[_task("t1", mutually_exclusive_with="t2"), _task("t2")])
    message = _errors(config)
    assert "'t2' is not mutually exclusive with 't1'" in message


def test_mutually_exclusive_with_unknown_task():
    config = _config(tasks=[_task("t1", mutually_exclusive_with="t9")])
    assert "task 't1' is mutually exclusive with unknown task 't9'" in _errors(config)


@pytest.mark.parametrize("day", [0, 11])
def test_event_day_outside_timeline(day):
    event = {"day": day, "type": "task_effort_increase", "task_id": "t1", "effort_increase": 1}
    message = _errors(_config(events=[event], total_days=10))
    assert f"task_effort_increase event on day {day} is outside the project timeline" in message


@pytest.mark.parametrize("day", [1, 10])
def test_event_on_first_or_last_day_is_allowed(day):
    event = {"day": day, "type": "task_effort_increase", "task_id": "t1", "effort_increase": 1}
    validate_scenario(_config(events=[event], total_days=10), contractor_skills=CONTRACTOR_SKILLS)


def test_event_unknown_employee():
    event = {"day": 3, "type": "employee_unavailable", "employee_id": "e9", "duration": 1}
    assert "refers to unknown employee 'e9'" in _errors(_config(events=[event]))


def test_event_unknown_task():
    event = {"day": 3, "type": "task_effort_increase", "task_id": "t9", "effort_increase": 1}
    assert "refers to unknown task 't9'" in _errors(_config(events=[event]))


def test_all_problems_reported_together():
    config = _config(tasks=[_task("t1", dependencies=["t9"]), _task("t1", required_skill="cobol")])
    message = _errors(config)
    assert "used by 2 tasks" in message
    assert "unknown task 't9'" in message
    assert "requires skill 'cobol'" in message


def test_reset_rejects_invalid_scenario(monkeypatch):
    config = _config(tasks=[_task("t1", dependencies=["t9"])])
    config.update({"name": "Broken", "seed": 0, "budget_total": 1000.0, "risks": []})
    monkeypatch.setitem(TASK_REGISTRY, "broken", lambda: config)

    with pytest.raises(ValueError, match="depends on unknown task 't9'"):
        AdaptiveProjectManagerEnv().reset(task_id="broken")


def test_scenario_contractor_skills_override_the_default():
    config = _config(tasks=[_task("t1", required_skill="cobol")])
    config["contractor_skills"] = ["cobol"]
    validate_scenario(config, contractor_skills=CONTRACTOR_SKILLS)

    config = _config(tasks=[_task("t1", required_skill="frontend")])
    config["contractor_skills"] = []
    with pytest.raises(ValueError, match="requires skill 'frontend'"):
        validate_scenario(config, contractor_skills=CONTRACTOR_SKILLS)


# --- Event types -------------------------------------------------------------


def test_unknown_event_type():
    event = {"day": 3, "type": "meteor_strike", "message": ""}
    assert "meteor_strike event on day 3 has unknown type" in _errors(_config(events=[event]))


def test_event_without_type():
    event = {"day": 3, "message": ""}
    assert "<untyped> event on day 3 has unknown type" in _errors(_config(events=[event]))


# --- Dependency cycles -------------------------------------------------------


def test_dependency_cycle():
    config = _config(tasks=[_task("t1", dependencies=["t2"]), _task("t2", dependencies=["t1"])])
    message = _errors(config)
    assert "dependency cycle: t1 -> t2 -> t1" in message
    assert message.count("dependency cycle") == 1


def test_self_dependency_is_a_cycle():
    config = _config(tasks=[_task("t1", dependencies=["t1"])])
    assert "dependency cycle: t1 -> t1" in _errors(config)


def test_dependency_cycle_through_task_added_by_event():
    event = {
        "day": 3,
        "type": "add_task",
        "task": _task("t9", dependencies=["t1"]).model_dump(),
        "message": "",
    }
    config = _config(tasks=[_task("t1", dependencies=["t9"])], events=[event])
    assert "dependency cycle: t1 -> t9 -> t1" in _errors(config)


def test_diamond_dependencies_are_not_a_cycle():
    tasks = [
        _task("t1"),
        _task("t2", dependencies=["t1"]),
        _task("t3", dependencies=["t1"]),
        _task("t4", dependencies=["t2", "t3"]),
    ]
    validate_scenario(_config(tasks=tasks), contractor_skills=CONTRACTOR_SKILLS)


# --- burnout_check fields ----------------------------------------------------


def _burnout_check(**overrides):
    event = {
        "day": 3,
        "type": "burnout_check",
        "threshold": 0.6,
        "affected_skills": ["qa"],
        "productivity_penalty": 0.5,
        "message": "",
    }
    event.update(overrides)
    return {k: v for k, v in event.items() if v is not None}


@pytest.mark.parametrize("duration", [None, 1, 4])
def test_valid_burnout_check(duration):
    event = _burnout_check(duration=duration)
    validate_scenario(_config(events=[event]), contractor_skills=CONTRACTOR_SKILLS)


@pytest.mark.parametrize("duration", [0, -2, 2.5, "4", True])
def test_burnout_check_duration_must_be_a_positive_int(duration):
    message = _errors(_config(events=[_burnout_check(duration=duration)]))
    assert "burnout_check event on day 3 has invalid 'duration'" in message


@pytest.mark.parametrize("skills", [[], "qa", ["qa", 3], [""]])
def test_burnout_check_affected_skills_must_be_a_non_empty_list_of_skills(skills):
    message = _errors(_config(events=[_burnout_check(affected_skills=skills)]))
    assert "burnout_check event on day 3 has invalid 'affected_skills'" in message


@pytest.mark.parametrize("field", ["threshold", "affected_skills", "productivity_penalty"])
def test_burnout_check_required_fields(field):
    event = _burnout_check()
    del event[field]
    assert f"burnout_check event on day 3 is missing '{field}'" in _errors(_config(events=[event]))


@pytest.mark.parametrize("field, value", [("threshold", 1.5), ("productivity_penalty", -0.1)])
def test_burnout_check_numbers_must_be_in_range(field, value):
    message = _errors(_config(events=[_burnout_check(**{field: value})]))
    assert f"burnout_check event on day 3 has invalid '{field}'" in message


# --- Other event fields ------------------------------------------------------


@pytest.mark.parametrize("duration", [0, 1.5])
def test_employee_unavailable_duration_must_be_a_positive_int(duration):
    event = {"day": 3, "type": "employee_unavailable", "employee_id": "e1", "duration": duration}
    message = _errors(_config(events=[event]))
    assert "employee_unavailable event on day 3 has invalid 'duration'" in message


def test_task_effort_increase_must_be_positive():
    event = {"day": 3, "type": "task_effort_increase", "task_id": "t1", "effort_increase": 0}
    message = _errors(_config(events=[event]))
    assert "task_effort_increase event on day 3 has invalid 'effort_increase'" in message


def test_add_task_needs_a_task():
    event = {"day": 3, "type": "add_task", "message": ""}
    assert "add_task event on day 3 is missing 'task'" in _errors(_config(events=[event]))


def test_event_message_is_optional():
    event = {"day": 3, "type": "employee_unavailable", "employee_id": "e1", "duration": 1}
    validate_scenario(_config(events=[event]), contractor_skills=CONTRACTOR_SKILLS)


def test_event_message_must_be_a_string():
    event = {
        "day": 3,
        "type": "employee_unavailable",
        "employee_id": "e1",
        "duration": 1,
        "message": 42,
    }
    message = _errors(_config(events=[event]))
    assert "employee_unavailable event on day 3 has invalid 'message' 42" in message


# --- contractor_skills -------------------------------------------------------


@pytest.mark.parametrize("skills", [[], "backend", ["backend", None], None])
def test_contractor_skills_must_be_a_non_empty_list_of_skills(skills):
    config = _config()
    config["contractor_skills"] = skills
    assert "contractor_skills must be a non-empty list of skills" in _errors(config)


def test_valid_contractor_skills():
    config = _config()
    config["contractor_skills"] = ["backend", "qa"]
    validate_scenario(config, contractor_skills=CONTRACTOR_SKILLS)
