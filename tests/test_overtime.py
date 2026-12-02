"""Tests for the request_overtime contingency."""

import pytest

from models import Assignment, ProjectAction
from server.environment import AdaptiveProjectManagerEnv

OVERTIME = ProjectAction(contingency_action="request_overtime")
NO_ACTION = ProjectAction()


def _emp(env, emp_id):
    return next(e for e in env.get_project_state().employees if e.id == emp_id)


def test_overtime_turns_off_when_not_requested(easy_env):
    easy_env.step(OVERTIME)
    assert easy_env.get_project_state().overtime_active is True

    for _ in range(3):
        easy_env.step(NO_ACTION)
        assert easy_env.get_project_state().overtime_active is False


def test_overtime_budget_premium_only_on_requested_days(easy_env):
    daily_rate = 2000.0  # easy scenario daily_burn_rate
    ps = easy_env.get_project_state()

    spent = ps.budget_spent
    easy_env.step(OVERTIME)
    assert ps.budget_spent - spent == pytest.approx(daily_rate * 1.3)

    for _ in range(3):
        spent = ps.budget_spent
        easy_env.step(NO_ACTION)
        assert ps.budget_spent - spent == pytest.approx(daily_rate)


def test_overtime_boost_removed_on_non_overtime_days(easy_env):
    easy_env.step(OVERTIME)
    for emp in easy_env.get_project_state().employees:
        assert emp.productivity_modifier == pytest.approx(
            AdaptiveProjectManagerEnv.OVERTIME_PRODUCTIVITY_BOOST
        )

    obs = easy_env.step(NO_ACTION)
    for emp in obs.employees:
        assert emp.productivity_modifier == pytest.approx(1.0)


def test_overtime_burnout_only_on_requested_days(easy_env):
    work_rate = AdaptiveProjectManagerEnv.BURNOUT_WORK_RATE
    overtime_rate = AdaptiveProjectManagerEnv.BURNOUT_OVERTIME_RATE
    # Bob (emp_2) works on the 3-effort backend task across several days.
    work = ProjectAction(assignments=[Assignment(employee_id="emp_2", task_id="task_2")])

    easy_env.step(work.model_copy(update={"contingency_action": "request_overtime"}))
    burnout = _emp(easy_env, "emp_2").burnout
    assert burnout == pytest.approx(work_rate + overtime_rate)

    easy_env.step(work)
    assert _emp(easy_env, "emp_2").assigned_task_id == "task_2"
    assert _emp(easy_env, "emp_2").burnout - burnout == pytest.approx(work_rate)
