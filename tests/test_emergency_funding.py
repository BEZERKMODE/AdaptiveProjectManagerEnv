"""Tests for the one-time emergency funding contingency."""

import pytest

from apm_env.models import ProjectAction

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


def test_original_budget_is_recorded_at_reset(env):
    ps = env.get_project_state()
    assert ps.budget_original == ps.budget_total


def test_funding_does_not_raise_the_budget_score(make_env):
    from apm_env.graders.base_grader import _compute_budget_score

    funded = make_env("medium")
    unfunded = make_env("medium")
    funded.step(FUNDING)
    unfunded.step(NO_ACTION)
    for _ in range(4):
        funded.step(NO_ACTION)
        unfunded.step(NO_ACTION)

    ps_funded = funded.get_project_state()
    assert ps_funded.budget_total > ps_funded.budget_original
    assert ps_funded.budget_spent == pytest.approx(unfunded.get_project_state().budget_spent)
    assert _compute_budget_score(ps_funded) == pytest.approx(
        _compute_budget_score(unfunded.get_project_state())
    )


def test_budget_score_is_measured_against_the_original_budget():
    from apm_env.graders.base_grader import _compute_budget_score
    from apm_env.models import ProjectState

    # Spent the whole original $80k, with $20k of emergency funding on top.
    state = ProjectState(budget_total=100000.0, budget_original=80000.0, budget_spent=80000.0)
    assert _compute_budget_score(state) == pytest.approx(0.7)

    # Overspending the original budget is penalized even if funding covered it.
    state.budget_spent = 88000.0
    assert _compute_budget_score(state) == pytest.approx(0.7 - 0.1)
