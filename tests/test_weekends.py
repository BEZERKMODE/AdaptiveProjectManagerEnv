"""
Calendar with weekends (plan #105).

With the weekends sim_config option, the weekend_days of every 7-day week
(default days 6 and 7) are not worked: no progress, the team recovers
burnout at the rest rate, running costs are weekend_cost_share of a working
day's, and overtime is refused. The days still count toward total_days, and
scheduled events still happen.
"""

from typing import Any, Dict, List, Optional

import pytest

import inference
from apm_env.models import Assignment, ProjectAction
from apm_env.policies import HeuristicPolicy
from apm_env.server.environment import AdaptiveProjectManagerEnv
from apm_env.tasks import TASK_REGISTRY, get_easy_task, validate_scenario

ON = {"weekends": True}
TASK_IDS = ("easy", "medium", "hard")
BOB_ON_TASK_2 = ProjectAction(assignments=[Assignment(employee_id="emp_2", task_id="task_2")])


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


def _to_day(env: AdaptiveProjectManagerEnv, day: int, action: ProjectAction) -> None:
    while env.get_project_state().day < day:
        env.step(action)


def test_off_by_default(env):
    assert env.WEEKENDS is False
    assert env.WEEKEND_DAYS == [6, 7]
    assert not any(env._is_weekend(d) for d in range(1, 30))


def test_the_calendar(monkeypatch):
    _register(monkeypatch, ON)
    env = _env()
    assert [d for d in range(1, 22) if env._is_weekend(d)] == [6, 7, 13, 14, 20, 21]
    assert env._working_days(12) == 10

    _register(monkeypatch, {**ON, "weekend_days": [7]})
    env = _env()
    assert [d for d in range(1, 22) if env._is_weekend(d)] == [7, 14, 21]


def test_no_work_on_a_weekend_and_work_resumes_after(monkeypatch):
    _register(monkeypatch, ON)
    env = _env()
    _to_day(env, 5, BOB_ON_TASK_2)  # Bob finishes task_2 (3 days + ramp-up) by day 4
    task_4 = ProjectAction(assignments=[Assignment(employee_id="emp_2", task_id="task_4")])
    env.step(task_4)  # day 6: weekend
    task = env._tasks_by_id()["task_4"]
    assert env.get_project_state().day == 6
    assert task.status == "in_progress"
    effort = task.remaining_effort
    obs = env.step(ProjectAction())  # day 7: weekend
    assert "Weekend (day 7): no work today" in obs.message
    assert task.remaining_effort == effort
    assert env._employees_by_id()["emp_2"].days_on_current_task == 0
    env.step(ProjectAction())  # day 8: back to work, with the first-day ramp-up
    assert effort - task.remaining_effort == pytest.approx(env.RAMP_UP_PENALTY)


def test_the_team_recovers_on_a_weekend(monkeypatch):
    _register(monkeypatch, ON)
    env = _env()
    _to_day(env, 5, BOB_ON_TASK_2)
    bob = env._employees_by_id()["emp_2"]
    before = bob.burnout
    env.step(ProjectAction())  # day 6
    assert bob.burnout == pytest.approx(max(0.0, before - env.REST_RECOVERY_RATE))


@pytest.mark.parametrize("share", [0.0, 0.5])
def test_weekend_costs(monkeypatch, share):
    _register(monkeypatch, {**ON, "weekend_cost_share": share})
    env = _env()
    _to_day(env, 5, ProjectAction())
    spent = env.get_project_state().budget_spent
    env.step(ProjectAction(contingency_action="request_overtime"))  # day 6
    daily = env._task_config["daily_burn_rate"]
    assert env.get_project_state().budget_spent - spent == pytest.approx(daily * share)


def test_overtime_is_refused_on_a_weekend(monkeypatch):
    _register(monkeypatch, ON)
    env = _env()
    _to_day(env, 5, BOB_ON_TASK_2)
    burnout = env._employees_by_id()["emp_2"].burnout
    obs = env.step(ProjectAction(contingency_action="request_overtime"))
    assert "No work on a weekend - overtime request refused" in obs.message
    assert not env.get_project_state().overtime_active
    assert env._employees_by_id()["emp_2"].burnout < burnout


def test_events_still_fire_on_a_weekend(monkeypatch):
    # medium: Bob is sick from day 6, a weekend day
    _register(monkeypatch, ON, base="medium")
    env = _env("medium")
    _to_day(env, 5, ProjectAction())
    obs = env.step(ProjectAction())
    assert "Bob is sick" in obs.message and "Weekend (day 6)" in obs.message
    assert not env._employees_by_id()["emp_2"].available


def test_weekends_count_toward_the_deadline(monkeypatch):
    _register(monkeypatch, ON)
    env = _env()
    obs = env._create_observation()
    steps = 0
    while not obs.done:
        obs = env.step(ProjectAction())
        steps += 1
    assert steps <= env.get_project_state().total_days
    assert obs.days_remaining == env.get_project_state().total_days - obs.day


def test_stakeholders_measure_the_schedule_in_working_days(monkeypatch):
    _register(monkeypatch, ON)
    env = _env()
    total = env.get_project_state().total_days  # 12: days 6 and 7 are off
    assert env._schedule_share(5) == pytest.approx(5 / 10)
    assert env._schedule_share(7) == pytest.approx(5 / 10)
    assert env._schedule_share(total) == 1.0


def test_settlement_charges_weekend_days_at_the_weekend_rate(monkeypatch):
    _register(monkeypatch, {**ON, "weekend_cost_share": 0.0})
    env = _env()
    _to_day(env, 2, ProjectAction())
    spent = env.get_project_state().budget_spent
    env._settle_remaining_days("stall")
    daily = env._task_config["daily_burn_rate"]
    # Days 3..12, of which 6 and 7 are weekends
    assert env.get_project_state().budget_spent - spent == pytest.approx(daily * 8)


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_weekends_make_the_project_harder(monkeypatch, task_id):
    def heuristic() -> float:
        env = _env(task_id)
        policy = HeuristicPolicy()
        obs = env._create_observation()
        while not obs.done:
            obs = env.step(policy.act(obs))
        assert obs.final_score is not None
        return obs.final_score

    plain = heuristic()
    _register(monkeypatch, ON, base=task_id)
    assert heuristic() < plain


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_degenerate_policies_stay_below_the_heuristic_with_weekends(monkeypatch, task_id):
    # The pure exploits only: with fewer working days, layering a real tool
    # such as overtime on the (calendar-unaware) heuristic can legitimately help
    from tests.test_exploit_policies import EXPLOITS

    _register(monkeypatch, ON, base=task_id)

    def play(policy) -> float:
        env = _env(task_id)
        obs = env._create_observation()
        while not obs.done:
            obs = env.step(policy.act(obs))
        assert obs.final_score is not None
        return obs.final_score

    heuristic = play(HeuristicPolicy())
    for exploit in EXPLOITS:
        if not exploit.layered:
            assert play(exploit()) < heuristic, exploit.name


@pytest.mark.parametrize(
    "days, message",
    [
        ([0, 6], "from 1 to 7"),
        ([6, 6], "must not repeat"),
        ([1, 2, 3, 4, 5, 6, 7], "at least one working day"),
    ],
)
def test_validation(days: List[int], message: str):
    config = get_easy_task()
    config["sim_config"] = {"weekends": True, "weekend_days": days}
    with pytest.raises(ValueError, match=message):
        validate_scenario(config)


def test_described_only_when_on():
    class Weekends(AdaptiveProjectManagerEnv):
        WEEKENDS = True

    assert "WEEKENDS" not in inference.SYSTEM_PROMPT
    prompt = inference.build_system_prompt(Weekends)
    assert "11. WEEKENDS: days 6, 7 of every 7-day week (project days 6, 7, 13, 14, 20, 21" in (
        prompt
    )
    assert "they cost nothing" in prompt
