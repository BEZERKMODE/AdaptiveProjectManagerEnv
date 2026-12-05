"""
Risk mitigation (plan #95): with the risk_mitigation sim_config option, the
agent can pay to mitigate a known risk before its trigger_day
(ProjectAction.mitigate_risks); the scheduled events linked to it then
happen with reduced impact (engine/events.py, mitigated_event), or not at
all. Off by default: requests are refused at no cost.
"""

from typing import Any, Callable, Dict, List, Optional

import pytest

from apm_env.models import ProjectAction, ProjectObservation, TaskState
from apm_env.policies import HeuristicPolicy
from apm_env.server.engine.events import mitigated_event
from apm_env.server.environment import AdaptiveProjectManagerEnv
from apm_env.tasks import TASK_REGISTRY, get_medium_task, validate_scenario

CONTRACTOR_SKILLS = AdaptiveProjectManagerEnv.CONTRACTOR_SKILLS
ENABLED = {"risk_mitigation": True}


def _register(
    monkeypatch,
    sim_config: Optional[Dict[str, Any]] = None,
    edit: Optional[Callable[[Dict[str, Any]], None]] = None,
    base: str = "medium",
) -> str:
    """Replace a shipped scenario, for this test, with a copy (same task_id and grader)."""
    make = TASK_REGISTRY[base]

    def scenario() -> Dict[str, Any]:
        config = make()
        if sim_config is not None:
            config["sim_config"] = dict(sim_config)
        if edit is not None:
            edit(config)
        return config

    monkeypatch.setitem(TASK_REGISTRY, base, scenario)
    return base


def _env(task_id: str = "medium") -> AdaptiveProjectManagerEnv:
    env = AdaptiveProjectManagerEnv()
    env.reset(task_id=task_id)
    return env


def _risk(env: AdaptiveProjectManagerEnv, risk_id: str):
    return next(r for r in env.get_project_state().risks if r.id == risk_id)


def _play(task_id: str, first_action: ProjectAction) -> List[ProjectObservation]:
    """The heuristic's episode, with first_action's mitigations added on day 1."""
    policy = HeuristicPolicy()
    env = AdaptiveProjectManagerEnv()
    obs = env.reset(task_id=task_id)
    trajectory = [obs]
    while not obs.done:
        action = policy.act(obs)
        if obs.day == 0:
            action = action.model_copy(update={"mitigate_risks": first_action.mitigate_risks})
        obs = env.step(action)
        trajectory.append(obs)
    return trajectory


MITIGATE_RISK_1 = ProjectAction(mitigate_risks=["risk_1"])


# --- Off by default -------------------------------------------------------------


def test_off_by_default(env):
    assert env.RISK_MITIGATION is False


def test_requests_are_refused_at_no_cost_when_off():
    baseline = _play("medium", ProjectAction())
    refused = _play("medium", ProjectAction(mitigate_risks=["risk_1", "risk_2"]))

    assert "Risk mitigation is not enabled in this scenario" in refused[1].message
    assert not any(r.mitigated for obs in refused for r in obs.risks)
    exclude = {"message", "metadata"}
    assert [o.model_dump(exclude=exclude) for o in refused] == [
        o.model_dump(exclude=exclude) for o in baseline
    ]


def test_an_empty_request_says_nothing(monkeypatch):
    _register(monkeypatch, ENABLED)
    obs = _env().step(ProjectAction())
    assert "itigat" not in obs.message


# --- Mitigating -------------------------------------------------------------------


def test_mitigation_costs_budget_and_marks_the_risk(monkeypatch):
    _register(monkeypatch, ENABLED)
    env = _env()
    plain = _env()
    plain.step(ProjectAction())
    running_cost = plain.get_project_state().budget_spent

    obs = env.step(MITIGATE_RISK_1)

    assert _risk(env, "risk_1").mitigated
    assert env.get_project_state().budget_spent == pytest.approx(
        running_cost + env.RISK_MITIGATION_COST
    )
    assert "Mitigated risk(s): risk_1 ($5,000)" in obs.message
    assert next(r for r in obs.risks if r.id == "risk_1").mitigated


def test_a_mitigated_absence_is_shorter(monkeypatch):
    baseline = _play("medium", ProjectAction())
    _register(monkeypatch, ENABLED)
    mitigated = _play("medium", MITIGATE_RISK_1)

    def bob(obs: ProjectObservation):
        return next(e for e in obs.employees if e.id == "emp_2")

    # 2 days x 0.5 = 1 day: Bob is back for day 7 instead of day 8
    assert not bob(baseline[6]).available
    assert bob(mitigated[6]).available
    assert "unavailable for 1 days" in mitigated[6].message
    assert "Mitigation of risk 'Backend developer illness' reduced its impact" in (
        mitigated[6].message
    )
    assert "Bob is sick and unavailable for 2 days" not in mitigated[6].message


def test_zero_impact_prevents_the_event(monkeypatch):
    _register(monkeypatch, {**ENABLED, "risk_mitigation_impact": 0.0})
    trajectory = _play("medium", ProjectAction(mitigate_risks=["risk_1", "risk_2"]))
    assert all(e.available for obs in trajectory for e in obs.employees)
    day10 = trajectory[10]
    assert "prevented its task_effort_increase event" in day10.message
    # The risk still happened (it was mitigated, not avoided by chance)
    assert all(r.triggered and r.mitigated for r in trajectory[-1].risks)


def test_mitigation_does_not_change_whether_a_stochastic_risk_happens(monkeypatch):
    def coin_flips(config: Dict[str, Any]) -> None:
        for risk in config["risks"]:
            risk.probability = 0.5

    _register(monkeypatch, {**ENABLED, "stochastic_risks": True}, coin_flips, base="hard")
    plain = _play("hard", ProjectAction())
    every_risk = [r.id for r in plain[0].risks]
    mitigated = _play("hard", ProjectAction(mitigate_risks=every_risk))
    # Compare the risks both episodes reached (one may end sooner)
    last_day = min(plain[-1].day, mitigated[-1].day)

    def outcomes(trajectory):
        return {
            r.id: r.triggered
            for r in trajectory[-1].risks
            if r.trigger_day is not None and r.trigger_day <= last_day
        }

    assert len(outcomes(plain)) >= 4
    assert outcomes(mitigated) == outcomes(plain)


# --- Rejections -------------------------------------------------------------------


def _reject(monkeypatch, risk_ids, edit=None, sim_config=None, days_before=0) -> str:
    _register(monkeypatch, {**ENABLED, **(sim_config or {})}, edit)
    env = _env()
    for _ in range(days_before):
        env.step(ProjectAction())
    spent = env.get_project_state().budget_spent
    plain = AdaptiveProjectManagerEnv()
    plain.reset(task_id="medium")
    for _ in range(days_before):
        plain.step(ProjectAction())
    obs = env.step(ProjectAction(mitigate_risks=risk_ids))
    plain.step(ProjectAction())
    # Nothing was charged for a rejected request
    assert env.get_project_state().budget_spent - spent == pytest.approx(
        plain.get_project_state().budget_spent - spent
    )
    return obs.message


def test_unknown_risk_is_rejected(monkeypatch):
    assert "Mitigation rejected: risk_9 (unknown risk)" in _reject(monkeypatch, ["risk_9"])


def test_a_risk_whose_day_has_come_is_rejected(monkeypatch):
    # Day 6's events happen at the start of day 6, before the agent's action
    message = _reject(monkeypatch, ["risk_1"], days_before=5)
    assert "risk_1 (too late: its trigger day has come)" in message


def test_a_risk_without_events_is_rejected(monkeypatch):
    def unlinked(config: Dict[str, Any]) -> None:
        config["risks"][0].trigger_day = 4  # Bob's day-6 absence now belongs to no risk

    message = _reject(monkeypatch, ["risk_1"], unlinked)
    assert "risk_1 (no scheduled event is linked to it)" in message


def test_a_risk_without_a_trigger_day_is_rejected(monkeypatch):
    def undated(config: Dict[str, Any]) -> None:
        config["risks"][0].trigger_day = None

    assert "risk_1 (it has no trigger day)" in _reject(monkeypatch, ["risk_1"], undated)


def test_mitigation_beyond_the_budget_is_rejected(monkeypatch):
    message = _reject(monkeypatch, ["risk_1"], sim_config={"risk_mitigation_cost": 1e9})
    assert "risk_1 (not enough budget)" in message


def test_spamming_a_risk_charges_once(monkeypatch):
    _register(monkeypatch, ENABLED)
    env = _env()
    spent = []
    messages = []
    for _ in range(3):
        obs = env.step(ProjectAction(mitigate_risks=["risk_1", "risk_1"]))
        spent.append(env.get_project_state().budget_spent)
        messages.append(obs.message)
    assert "Mitigated risk(s): risk_1 ($5,000)" in messages[0]
    assert "risk_1 (already mitigated)" in messages[0]  # the duplicate in the same request
    assert all("risk_1 (already mitigated)" in m for m in messages[1:])
    daily = spent[2] - spent[1]
    assert spent[1] - spent[0] == pytest.approx(daily)  # no second charge


# --- Exploit check: mitigation pays nothing by itself ------------------------------


def test_mitigation_earns_no_reward(monkeypatch):
    _register(monkeypatch, ENABLED)
    mitigated = _env().step(MITIGATE_RISK_1)
    plain = _env().step(ProjectAction())
    assert mitigated.reward_breakdown == plain.reward_breakdown
    assert mitigated.reward == plain.reward


def test_mitigating_every_risk_every_day_is_the_same_as_once(monkeypatch):
    # Spamming the action can't charge, or pay, more than one mitigation per risk
    _register(monkeypatch, ENABLED)
    once = _play("medium", ProjectAction(mitigate_risks=["risk_1", "risk_2"]))

    policy = HeuristicPolicy()
    env = AdaptiveProjectManagerEnv()
    obs = env.reset(task_id="medium")
    spam = [obs]
    while not obs.done:
        action = policy.act(obs).model_copy(update={"mitigate_risks": ["risk_1", "risk_2"]})
        obs = env.step(action)
        spam.append(obs)

    exclude = {"message", "metadata"}
    assert [o.model_dump(exclude=exclude) for o in spam] == [
        o.model_dump(exclude=exclude) for o in once
    ]


# --- Reduced impact per event type --------------------------------------------------


@pytest.mark.parametrize(
    "event, impact, expected",
    [
        ({"type": "employee_unavailable", "duration": 3}, 0.5, {"duration": 1}),
        ({"type": "employee_unavailable", "duration": 4}, 0.5, {"duration": 2}),
        ({"type": "employee_unavailable", "duration": 1}, 0.5, None),
        ({"type": "task_effort_increase", "effort_increase": 3.0}, 0.5, {"effort_increase": 1.5}),
        (
            {"type": "burnout_check", "productivity_penalty": 0.5},
            0.5,
            {"productivity_penalty": 0.75},
        ),
        (
            {"type": "burnout_check", "productivity_penalty": 0.5},
            1.0,
            {"productivity_penalty": 0.5},
        ),
        ({"type": "task_effort_increase", "effort_increase": 3.0}, 0.0, None),
    ],
)
def test_mitigated_event(event, impact, expected):
    event = {"day": 5, "message": "full impact", **event}
    scaled = mitigated_event(event, impact)
    if expected is None:
        assert scaled is None
    else:
        assert scaled is not None
        for key, value in expected.items():
            assert scaled[key] == pytest.approx(value)
        assert scaled["message"] is None  # the default message describes the scaled event
        assert event["message"] == "full impact"  # the scenario's event is untouched


@pytest.mark.parametrize("as_model", [False, True])
def test_a_mitigated_new_task_is_smaller(as_model):
    task = TaskState(id="t", required_skill="qa", original_effort=4.0, remaining_effort=4.0)
    event = {"day": 3, "type": "add_task", "task": task if as_model else task.model_dump()}
    scaled = mitigated_event(event, 0.25)
    assert scaled is not None
    assert scaled["task"]["original_effort"] == 1.0
    assert scaled["task"]["remaining_effort"] == 1.0
    assert task.original_effort == 4.0


# --- Configuration ---------------------------------------------------------------


@pytest.mark.parametrize(
    "sim_config, expected",
    [
        ({"risk_mitigation": 1}, "sim_config.risk_mitigation"),
        ({"risk_mitigation_cost": -1.0}, "sim_config.risk_mitigation_cost"),
        ({"risk_mitigation_impact": 1.5}, "sim_config.risk_mitigation_impact"),
    ],
)
def test_invalid_mitigation_config_is_rejected(sim_config, expected):
    config = get_medium_task()
    config["sim_config"] = sim_config
    with pytest.raises(ValueError, match=expected):
        validate_scenario(config, contractor_skills=CONTRACTOR_SKILLS)
