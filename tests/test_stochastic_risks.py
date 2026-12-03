"""
Stochastic risks (plan #94): with the stochastic_risks sim_config option, a
risk happens on its trigger_day with its probability, and the scheduled
events linked to it (tasks/risks.py) are skipped when it doesn't.

The option is off by default; tests/test_risks.py pins the default
behaviour (every risk fires on its day, probability unused).
"""

import random
from typing import Any, Callable, Dict, List, Optional

import pytest

from apm_env.models import ProjectAction, ProjectObservation
from apm_env.policies import HeuristicPolicy, IdlePolicy, Policy
from apm_env.server.engine.base import stream_rng
from apm_env.server.environment import AdaptiveProjectManagerEnv
from apm_env.tasks import TASK_REGISTRY, get_medium_task, validate_scenario
from apm_env.tasks.risks import linked_risk_id

CONTRACTOR_SKILLS = AdaptiveProjectManagerEnv.CONTRACTOR_SKILLS


def _register(
    monkeypatch,
    base: str = "medium",
    sim_config: Optional[Dict[str, Any]] = None,
    edit: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> str:
    """
    Replace a shipped scenario, for this test, with a copy with sim_config and edits.

    It keeps the scenario's task_id, so the same grader and technical-debt
    rules apply. Play any baseline before calling this.
    """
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


def _set_probability(probability: float) -> Callable[[Dict[str, Any]], None]:
    def edit(config: Dict[str, Any]) -> None:
        for risk in config["risks"]:
            risk.probability = probability

    return edit


def _play(task_id: str, policy: Optional[Policy] = None) -> List[ProjectObservation]:
    policy = policy or HeuristicPolicy()
    env = AdaptiveProjectManagerEnv()
    obs = env.reset(task_id=task_id)
    policy.reset()
    trajectory = [obs]
    while not obs.done:
        obs = env.step(policy.act(obs))
        trajectory.append(obs)
    return trajectory


def _comparable(obs: ProjectObservation) -> Dict[str, Any]:
    return obs.model_dump(exclude={"metadata"})


def test_off_by_default(env):
    assert env.STOCHASTIC_RISKS is False
    assert env.sim_config.stochastic_risks is False


@pytest.mark.parametrize("base", ["medium", "hard"])
def test_certain_risks_play_exactly_like_the_default(monkeypatch, base):
    # The shipped risks all have probability 1.0, so turning the option on
    # changes nothing: same events, same rewards, same score.
    baseline = _play(base)
    task_id = _register(monkeypatch, base, {"stochastic_risks": True})
    stochastic = _play(task_id)
    assert [_comparable(o) for o in stochastic] == [_comparable(o) for o in baseline]


def test_impossible_risks_skip_their_events(monkeypatch):
    task_id = _register(monkeypatch, "medium", {"stochastic_risks": True}, _set_probability(0.0))
    trajectory = _play(task_id)

    # Bob's day-6 absence (risk_1) never happens, nor does the day-10 effort increase (risk_2)
    assert all(e.available for obs in trajectory for e in obs.employees if e.id == "emp_2")
    assert not any(r.triggered for r in trajectory[-1].risks)
    day6 = next(o for o in trajectory if o.day == 6)
    assert "did not materialize" in day6.message
    assert "unavailable" not in day6.message
    assert not any("needs more effort" in o.message for o in trajectory)


def test_impossible_risks_have_no_effect_when_the_option_is_off(monkeypatch):
    baseline = _play("medium")
    task_id = _register(monkeypatch, "medium", None, _set_probability(0.0))
    edited = _play(task_id)
    reserved = {"risks", "metadata"}
    assert [o.model_dump(exclude=reserved) for o in edited] == [
        o.model_dump(exclude=reserved) for o in baseline
    ]


def _outcomes(trajectory: List[ProjectObservation]) -> Dict[str, bool]:
    return {r.id: r.triggered for r in trajectory[-1].risks}


def test_outcomes_follow_the_risks_stream(monkeypatch):
    task_id = _register(monkeypatch, "hard", {"stochastic_risks": True}, _set_probability(0.5))
    trajectory = _play(task_id)

    config = TASK_REGISTRY[task_id]()
    rng = stream_rng(config["seed"], "risks")
    expected: Dict[str, bool] = {}
    # Drawn day by day, in scenario order within a day
    for day in range(1, config["total_days"] + 1):
        for risk in config["risks"]:
            if risk.trigger_day == day:
                expected[risk.id] = rng.random() < 0.5
    assert _outcomes(trajectory) == expected
    # With six coin flips this seed gives a mix, so both branches are exercised
    assert set(expected.values()) == {True, False}


def test_outcomes_are_deterministic_and_independent_of_the_actions(monkeypatch):
    task_id = _register(monkeypatch, "hard", {"stochastic_risks": True}, _set_probability(0.5))
    first = _play(task_id)
    second = _play(task_id)
    idle = _play(task_id, IdlePolicy())

    assert [_comparable(o) for o in first] == [_comparable(o) for o in second]
    assert _outcomes(idle) == _outcomes(first)


def test_other_random_streams_are_unaffected(monkeypatch):
    # Drawing risks must not shift effort uncertainty or tech-debt delays
    task_id = _register(monkeypatch, "hard", {"stochastic_risks": True})
    env = AdaptiveProjectManagerEnv()
    env.reset(task_id=task_id)
    seed = env._task_config["seed"]
    effort = stream_rng(seed, "effort")
    assert env._effort_rng.random() == effort.random()
    assert isinstance(env._risk_rng, random.Random)


def test_events_linked_to_no_risk_always_fire(monkeypatch):
    def edit(config: Dict[str, Any]) -> None:
        _set_probability(0.0)(config)
        # Move risk_1 off day 6, so Bob's absence belongs to no risk
        config["risks"][0].trigger_day = 3

    task_id = _register(monkeypatch, "medium", {"stochastic_risks": True}, edit)
    trajectory = _play(task_id)
    day6 = next(o for o in trajectory if o.day == 6)
    assert not next(e for e in day6.employees if e.id == "emp_2").available
    assert "unavailable" in day6.message


def test_explicit_risk_id_links_a_later_event(monkeypatch):
    # The day-10 effort increase belongs to risk_1 (day 6) instead of risk_2
    def edit(config: Dict[str, Any]) -> None:
        config["risks"][0].probability = 0.0  # risk_1 never happens
        config["risks"][1].probability = 1.0
        config["scheduled_events"][1]["risk_id"] = "risk_1"

    task_id = _register(monkeypatch, "medium", {"stochastic_risks": True}, edit)
    trajectory = _play(task_id)
    assert not any("needs more effort" in o.message for o in trajectory)
    assert _outcomes(trajectory) == {"risk_1": False, "risk_2": True}


# --- Linking events to risks -------------------------------------------------


def _risk(risk_id: str, day: Optional[int]) -> Dict[str, Any]:
    return {"id": risk_id, "trigger_day": day}


def test_linked_risk_id_rules():
    risks = [_risk("a", 3), _risk("b", 5), _risk("c", 5)]
    assert linked_risk_id({"day": 3}, risks) == "a"
    assert linked_risk_id({"day": 4}, risks) is None  # no risk due that day
    assert linked_risk_id({"day": 5}, risks) is None  # ambiguous: two risks due
    assert linked_risk_id({"day": 5, "risk_id": "b"}, risks) == "b"
    assert linked_risk_id({"day": 9, "risk_id": "a"}, risks) == "a"


def _validate(edit: Callable[[Dict[str, Any]], None]) -> None:
    config = get_medium_task()
    edit(config)
    validate_scenario(config, contractor_skills=CONTRACTOR_SKILLS)


@pytest.mark.parametrize(
    "risk_id, expected",
    [
        ("risk_9", "refers to unknown risk 'risk_9'"),
        ("risk_2", "is linked to risk 'risk_2', which is not due until day 10"),
        (7, "has invalid 'risk_id' 7 (expected a risk id)"),
    ],
)
def test_invalid_risk_links_are_rejected(risk_id, expected):
    def edit(config: Dict[str, Any]) -> None:
        config["scheduled_events"][0]["risk_id"] = risk_id  # the day-6 event

    with pytest.raises(ValueError) as exc_info:
        _validate(edit)
    assert expected in str(exc_info.value)


def test_a_linked_risk_needs_a_trigger_day():
    def edit(config: Dict[str, Any]) -> None:
        config["risks"][0].trigger_day = None
        config["scheduled_events"][0]["risk_id"] = "risk_1"

    with pytest.raises(ValueError, match="refers to risk 'risk_1', which has no trigger_day"):
        _validate(edit)


def test_duplicate_risk_ids_are_rejected():
    def edit(config: Dict[str, Any]) -> None:
        config["risks"][1].id = "risk_1"

    with pytest.raises(ValueError, match="risk id 'risk_1' is used by 2 risks"):
        _validate(edit)


def test_valid_explicit_links_pass():
    def edit(config: Dict[str, Any]) -> None:
        config["scheduled_events"][0]["risk_id"] = "risk_1"  # same day
        config["scheduled_events"][1]["risk_id"] = "risk_1"  # a later day

    _validate(edit)


@pytest.mark.parametrize("probability", [-0.1, 1.5])
def test_probability_must_be_between_0_and_1(probability):
    from apm_env.models import RiskState

    with pytest.raises(ValueError):
        RiskState(id="r", probability=probability)


def test_stochastic_risks_must_be_a_bool():
    config = get_medium_task()
    config["sim_config"] = {"stochastic_risks": "yes"}
    with pytest.raises(ValueError, match="sim_config.stochastic_risks"):
        validate_scenario(config, contractor_skills=CONTRACTOR_SKILLS)


# --- Exploit check -------------------------------------------------------------


def test_no_action_changes_the_draws(monkeypatch):
    # Whatever the agent does, the same risks happen: they can't be re-rolled.
    task_id = _register(monkeypatch, "hard", {"stochastic_risks": True}, _set_probability(0.5))
    env = AdaptiveProjectManagerEnv()
    obs = env.reset(task_id=task_id)
    while not obs.done:
        obs = env.step(ProjectAction(contingency_action="hire_contractor"))
    # The episode failed early (budget): compare the risks drawn by then
    drawn = {r.id for r in obs.risks if r.trigger_day is not None and r.trigger_day <= obs.day}
    assert drawn
    expected = _outcomes(_play(task_id))
    assert {k: v for k, v in _outcomes([obs]).items() if k in drawn} == {
        k: v for k, v in expected.items() if k in drawn
    }
