"""
Hiring lead time and releasing the contractor (plan #99).

contractor_lead_time (default 0) delays a hired contractor's first working
day; contractor_release (default off) lets the agent let the contractor go
with ProjectAction.release_contractor. The defaults keep today's instant,
permanent hire.
"""

from typing import Any, Dict, List, Optional

import pytest

import inference
from apm_env.models import Assignment, ProjectAction, ProjectObservation
from apm_env.policies import HeuristicPolicy
from apm_env.server.environment import AdaptiveProjectManagerEnv
from apm_env.tasks import TASK_REGISTRY, get_easy_task, validate_scenario

HIRE = ProjectAction(contingency_action="hire_contractor")
RELEASE = ProjectAction(release_contractor=True)
CONTRACTOR_ON_TASK_2 = ProjectAction(
    assignments=[Assignment(employee_id="contractor_1", task_id="task_2")]
)


def _register(monkeypatch, sim_config: Optional[Dict[str, Any]], base: str = "easy") -> None:
    make = TASK_REGISTRY[base]

    def scenario() -> Dict[str, Any]:
        config = make()
        if sim_config is not None:
            config["sim_config"] = dict(sim_config)
        return config

    monkeypatch.setitem(TASK_REGISTRY, base, scenario)


def _env(base: str = "easy") -> AdaptiveProjectManagerEnv:
    env = AdaptiveProjectManagerEnv()
    env.reset(task_id=base)
    return env


def _ids(env: AdaptiveProjectManagerEnv) -> List[str]:
    return [e.id for e in env.get_project_state().employees]


def _spent_per_day(env: AdaptiveProjectManagerEnv, actions: List[ProjectAction]) -> List[float]:
    spent = []
    for action in actions:
        before = env.get_project_state().budget_spent
        env.step(action)
        spent.append(env.get_project_state().budget_spent - before)
    return spent


STAFF = 2000.0  # easy: daily_burn_rate for the whole team
FEE = 2 * STAFF
CONTRACTOR_DAY = 0.5 * STAFF


def test_defaults_keep_the_instant_permanent_hire(env):
    assert env.CONTRACTOR_LEAD_TIME == 0
    assert env.CONTRACTOR_RELEASE is False
    obs = env.step(HIRE)
    assert "contractor_1" in [e.id for e in obs.employees]


# --- Lead time ---------------------------------------------------------------------


def test_a_contractor_with_a_lead_time_arrives_later(monkeypatch):
    _register(monkeypatch, {"contractor_lead_time": 2})
    env = _env()
    obs = env.step(HIRE)  # day 1
    assert "contractor_1" not in _ids(env)
    assert env.get_project_state().contractor_arrival_day == 3
    assert "starts on day 3 (2-day lead time)" in obs.message

    obs = env.step(CONTRACTOR_ON_TASK_2)  # day 2: not here yet
    assert "contractor_1->task_2 (unknown employee)" in obs.message

    obs = env.step(CONTRACTOR_ON_TASK_2)  # day 3: arrives and works
    assert "Contractor arrived" in obs.message
    assert env._employees_by_id()["contractor_1"].assigned_task_id == "task_2"
    assert env.get_project_state().contractor_arrival_day is None


def test_the_fee_is_paid_at_once_and_the_daily_cost_from_arrival(monkeypatch):
    _register(monkeypatch, {"contractor_lead_time": 2})
    spent = _spent_per_day(_env(), [HIRE, ProjectAction(), ProjectAction(), ProjectAction()])
    assert spent == pytest.approx(
        [STAFF + FEE, STAFF, STAFF + CONTRACTOR_DAY, STAFF + CONTRACTOR_DAY]
    )


def test_hiring_twice_still_hires_once(monkeypatch):
    _register(monkeypatch, {"contractor_lead_time": 1})
    env = _env()
    spent = _spent_per_day(env, [HIRE, HIRE, HIRE])
    assert spent == pytest.approx([STAFF + FEE, STAFF + CONTRACTOR_DAY, STAFF + CONTRACTOR_DAY])
    assert _ids(env).count("contractor_1") == 1


def test_a_contractor_due_after_the_deadline_never_arrives(monkeypatch):
    _register(monkeypatch, {"contractor_lead_time": 50})
    env = _env()
    obs = env.step(HIRE)
    while not obs.done:
        obs = env.step(ProjectAction())
    assert "contractor_1" not in _ids(env)


# --- Release ------------------------------------------------------------------------


def test_release_is_refused_when_off():
    env = _env()
    env.step(HIRE)
    obs = env.step(RELEASE)
    assert "Releasing the contractor is not enabled in this scenario" in obs.message
    assert "contractor_1" in _ids(env)
    assert env.get_project_state().contractor_released is False


def test_release_stops_the_cost_and_frees_the_task(monkeypatch):
    _register(monkeypatch, {"contractor_release": True})
    env = _env()
    env.step(HIRE)
    env.step(CONTRACTOR_ON_TASK_2)
    spent = _spent_per_day(env, [RELEASE, ProjectAction()])

    assert spent == pytest.approx([STAFF, STAFF])
    assert "contractor_1" not in _ids(env)
    assert env._tasks_by_id()["task_2"].assigned_employees == []
    assert env.get_project_state().contractor_released


def test_release_before_arrival_cancels_it(monkeypatch):
    _register(monkeypatch, {"contractor_release": True, "contractor_lead_time": 2})
    env = _env()
    env.step(HIRE)
    obs = env.step(RELEASE)
    assert "released before starting; the fee is not refunded" in obs.message
    for _ in range(3):
        env.step(ProjectAction())
    assert "contractor_1" not in _ids(env)


def test_release_without_a_contractor_and_rehiring_are_refused(monkeypatch):
    _register(monkeypatch, {"contractor_release": True})
    env = _env()
    obs = env.step(RELEASE)
    assert "Release refused - no contractor on the team" in obs.message
    env.step(HIRE)
    env.step(RELEASE)
    obs = env.step(RELEASE)
    assert "no contractor on the team" in obs.message
    spent = _spent_per_day(env, [HIRE])  # once per episode: no second fee
    assert spent == pytest.approx([STAFF])
    assert "contractor_1" not in _ids(env)


# --- Exploit checks -----------------------------------------------------------------


def test_release_earns_no_reward(monkeypatch):
    _register(monkeypatch, {"contractor_release": True})
    released, kept = _env(), _env()
    for env in (released, kept):
        env.step(HIRE)
    a = released.step(RELEASE)
    b = kept.step(ProjectAction())
    assert a.reward_breakdown == b.reward_breakdown


def test_a_released_contractor_no_longer_dilutes_team_burnout(monkeypatch):
    # Hire-and-release can't buy a permanently fresh "team member" for the fee
    _register(monkeypatch, {"contractor_release": True})
    env = _env()
    env.step(HIRE)
    obs = env.step(RELEASE)
    staff = list(obs.employees)
    assert obs.average_burnout == pytest.approx(sum(e.burnout for e in staff) / len(staff))
    assert all(e.id != "contractor_1" for e in staff)


def _play(task_id: str, layer) -> ProjectObservation:
    policy = HeuristicPolicy()
    env = AdaptiveProjectManagerEnv()
    obs = env.reset(task_id=task_id)
    while not obs.done:
        obs = env.step(layer(obs, policy.act(obs)))
    return obs


@pytest.mark.parametrize("task_id", ["easy", "medium", "hard"])
def test_hire_and_release_churn_does_not_beat_the_heuristic(monkeypatch, task_id):
    heuristic = _play(task_id, lambda obs, action: action)
    _register(monkeypatch, {"contractor_release": True, "contractor_lead_time": 1}, task_id)

    def churn(obs: ProjectObservation, action: ProjectAction) -> ProjectAction:
        if obs.day % 2 == 0:
            return action.model_copy(update={"contingency_action": "hire_contractor"})
        return action.model_copy(update={"release_contractor": True})

    churned = _play(task_id, churn)
    assert churned.final_score is not None and heuristic.final_score is not None
    assert churned.final_score <= heuristic.final_score + 1e-9


# --- Configuration and prompt --------------------------------------------------------


@pytest.mark.parametrize(
    "sim_config, expected",
    [
        ({"contractor_lead_time": -1}, "sim_config.contractor_lead_time"),
        ({"contractor_lead_time": 1.5}, "sim_config.contractor_lead_time"),
        ({"contractor_release": "yes"}, "sim_config.contractor_release"),
    ],
)
def test_invalid_contractor_config_is_rejected(sim_config, expected):
    config = get_easy_task()
    config["sim_config"] = sim_config
    with pytest.raises(ValueError, match=expected):
        validate_scenario(config, contractor_skills=AdaptiveProjectManagerEnv.CONTRACTOR_SKILLS)


def test_the_prompt_and_schema_follow_the_options():
    class Options(AdaptiveProjectManagerEnv):
        CONTRACTOR_LEAD_TIME = 3
        CONTRACTOR_RELEASE = True

    assert "LEAD TIME" not in inference.SYSTEM_PROMPT
    assert "release_contractor" not in inference.SYSTEM_PROMPT
    assert "release_contractor" not in inference.action_json_schema()["properties"]

    prompt = inference.build_system_prompt(Options)
    assert "starts working 3 day(s) later" in prompt
    assert '"release_contractor": true lets the contractor go' in prompt
    schema = inference.action_json_schema(Options)
    assert schema["properties"]["release_contractor"]["type"] == "boolean"
