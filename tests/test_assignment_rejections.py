"""Tests for the messages reported when an assignment can't be carried out."""

import pytest

from apm_env.models import Assignment, ProjectAction


def _assign(*pairs):
    return ProjectAction(assignments=[Assignment(employee_id=e, task_id=t) for e, t in pairs])


def _task(env, task_id):
    return next(t for t in env.get_project_state().tasks if t.id == task_id)


def _emp(env, emp_id):
    return next(e for e in env.get_project_state().employees if e.id == emp_id)


@pytest.mark.parametrize(
    "emp_id, task_id, reason",
    [
        ("emp_9", "task_1", "unknown employee"),
        ("emp_1", "task_99", "unknown task"),
        ("emp_1", "task_3", "task has unfinished dependencies"),
    ],
)
def test_rejected_assignment_is_reported(easy_env, emp_id, task_id, reason):
    obs = easy_env.step(_assign((emp_id, task_id)))

    assert f"{emp_id}->{task_id} ({reason})" in obs.message
    assert _emp(easy_env, "emp_1").assigned_task_id is None


def test_assignment_to_unavailable_employee_is_reported(easy_env):
    _emp(easy_env, "emp_1").available = False

    obs = easy_env.step(_assign(("emp_1", "task_1")))

    assert "emp_1->task_1 (employee unavailable)" in obs.message


@pytest.mark.parametrize("status", ["done", "cancelled", "deferred"])
def test_assignment_to_resolved_task_is_reported(easy_env, status):
    _task(easy_env, "task_1").status = status

    obs = easy_env.step(_assign(("emp_1", "task_1")))

    assert f"emp_1->task_1 (task is {status})" in obs.message


def test_repeated_rejections_are_reported_once(easy_env):
    obs = easy_env.step(_assign(("emp_9", "task_1"), ("emp_9", "task_1")))

    assert obs.message.count("emp_9->task_1") == 1


def test_valid_assignment_is_not_reported(easy_env):
    obs = easy_env.step(_assign(("emp_1", "task_1")))

    assert "rejected" not in obs.message.lower()
