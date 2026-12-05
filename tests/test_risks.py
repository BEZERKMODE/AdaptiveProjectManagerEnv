"""
Tests that pin how risks behave by default (plan #62).

With the stochastic_risks sim_config option off (the default, and every
shipped scenario), RiskState.probability is not read and every risk triggers
deterministically on its trigger_day; with the risk_mitigation option off
(also the default), nothing sets or reads RiskState.mitigated. These tests
document that; tests/test_stochastic_risks.py (plan #94) and
tests/test_risk_mitigation.py (plan #95) cover the options.
"""

import pytest

from apm_env.models import ProjectAction
from apm_env.server.environment import AdaptiveProjectManagerEnv
from inference import get_heuristic_action

SCENARIOS_WITH_RISKS = ("medium", "hard")


def _heuristic(obs) -> ProjectAction:
    return get_heuristic_action(
        tasks=obs.tasks,
        employees=obs.employees,
        day=obs.day,
        days_remaining=obs.days_remaining,
        average_burnout=obs.average_burnout,
    )


def _play(env: AdaptiveProjectManagerEnv, task_id: str, edit_risks=None):
    """Play a heuristic episode, optionally editing the risks after reset."""
    obs = env.reset(task_id=task_id)
    if edit_risks is not None:
        for risk in env.get_project_state().risks:
            edit_risks(risk)
        obs = env._create_observation()
    trajectory = [obs]
    while not obs.done:
        obs = env.step(_heuristic(obs))
        trajectory.append(obs)
    return trajectory


@pytest.mark.parametrize("task_id", SCENARIOS_WITH_RISKS)
def test_risks_trigger_on_their_day(task_id):
    env = AdaptiveProjectManagerEnv()
    trajectory = _play(env, task_id)
    risks = trajectory[0].risks
    assert risks, "the scenario should define risks"

    for obs in trajectory:
        for risk in obs.risks:
            assert risk.triggered == (obs.day >= risk.trigger_day), (obs.day, risk.id)


@pytest.mark.parametrize("task_id", SCENARIOS_WITH_RISKS)
@pytest.mark.parametrize("probability", [0.0, 0.5])
def test_probability_does_not_make_risks_random(task_id, probability):
    def unlikely(risk):
        risk.probability = probability

    baseline = _play(AdaptiveProjectManagerEnv(), task_id)
    edited = _play(AdaptiveProjectManagerEnv(), task_id, unlikely)

    # Every risk still fires on its day, and the episode is otherwise identical.
    _assert_same_except_reserved_fields(baseline, edited)


@pytest.mark.parametrize("task_id", SCENARIOS_WITH_RISKS)
def test_mitigated_does_not_prevent_risks(task_id):
    def mitigate(risk):
        risk.mitigated = True

    baseline = _play(AdaptiveProjectManagerEnv(), task_id)
    edited = _play(AdaptiveProjectManagerEnv(), task_id, mitigate)

    _assert_same_except_reserved_fields(baseline, edited)
    # Nothing resets the flag either.
    assert all(risk.mitigated for risk in edited[-1].risks)


@pytest.mark.parametrize("task_id", SCENARIOS_WITH_RISKS)
def test_the_environment_never_sets_mitigated(task_id):
    trajectory = _play(AdaptiveProjectManagerEnv(), task_id)
    assert not any(risk.mitigated for obs in trajectory for risk in obs.risks)


def _assert_same_except_reserved_fields(baseline, edited):
    reserved = {"probability", "mitigated"}
    assert len(baseline) == len(edited)
    for before, after in zip(baseline, edited):
        assert before.reward == after.reward
        assert before.final_score == after.final_score
        assert before.model_dump(exclude={"risks", "metadata"}) == after.model_dump(
            exclude={"risks", "metadata"}
        )
        assert [r.model_dump(exclude=reserved) for r in before.risks] == [
            r.model_dump(exclude=reserved) for r in after.risks
        ]
