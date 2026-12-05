"""Tests for the daily budget charge."""

import pytest

from apm_env.models import ProjectAction

NO_ACTION = ProjectAction()


def _daily_cost(env, action=NO_ACTION):
    ps = env.get_project_state()
    spent = ps.budget_spent
    env.step(action)
    return ps.budget_spent - spent


def test_full_team_costs_the_daily_burn_rate(medium_env):
    assert _daily_cost(medium_env) == pytest.approx(3000.0)


def test_absent_employee_is_not_charged(medium_env):
    """Bob (emp_2) is off on days 6-7 of medium: 3 of 4 staff are charged."""
    while medium_env.get_project_state().day < 5:
        medium_env.step(NO_ACTION)

    assert _daily_cost(medium_env) == pytest.approx(3000.0 * 3 / 4)  # day 6
    assert _daily_cost(medium_env) == pytest.approx(3000.0 * 3 / 4)  # day 7
    assert _daily_cost(medium_env) == pytest.approx(3000.0)  # day 8, Bob is back


def test_overtime_premium_scales_with_staff_present(medium_env):
    while medium_env.get_project_state().day < 5:
        medium_env.step(NO_ACTION)

    cost = _daily_cost(medium_env, ProjectAction(contingency_action="request_overtime"))
    assert cost == pytest.approx(3000.0 * 3 / 4 * 1.3)
