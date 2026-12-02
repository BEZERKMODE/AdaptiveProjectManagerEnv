"""Tests for the one-time emergency funding contingency."""

import pytest

from models import ProjectAction

FUNDING = ProjectAction(contingency_action="request_emergency_funding")
NO_ACTION = ProjectAction()


def test_first_request_adds_funding_at_a_satisfaction_cost(medium_env):
    ps = medium_env.get_project_state()

    obs = medium_env.step(FUNDING)

    assert ps.budget_total == pytest.approx(80000.0 + 20000.0)
    assert "Emergency funding requested" in obs.message
    assert ps.stakeholder_satisfaction < 1.0


def test_funding_can_only_be_requested_once(make_env):
    once = make_env("medium")
    repeated = make_env("medium")
    for env, later in ((once, NO_ACTION), (repeated, FUNDING)):
        env.step(FUNDING)
        for _ in range(4):
            obs = env.step(later)

    ps_once, ps_repeated = once.get_project_state(), repeated.get_project_state()
    assert ps_repeated.budget_total == pytest.approx(100000.0)
    assert ps_repeated.budget_total == pytest.approx(ps_once.budget_total)
    # Refused requests cost no further stakeholder satisfaction.
    assert ps_repeated.stakeholder_satisfaction == pytest.approx(ps_once.stakeholder_satisfaction)
    assert "already used" in obs.message
