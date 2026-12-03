"""
The rest action (plan #96): ProjectAction.rest gives employees a day off.

A rested employee does no work that day but keeps their task, is still paid,
and recovers REST_RECOVERY_RATE burnout (more than an idle day's
BURNOUT_RECOVERY_RATE). It is always available: an empty list (the default)
changes nothing.
"""

from typing import Dict

import pytest

from apm_env.models import Assignment, ProjectAction
from apm_env.server.environment import AdaptiveProjectManagerEnv
from apm_env.tasks import TASK_REGISTRY

BOB_ON_TASK_2 = ProjectAction(assignments=[Assignment(employee_id="emp_2", task_id="task_2")])
REST_BOB = ProjectAction(rest=["emp_2"])


def _bob(env: AdaptiveProjectManagerEnv):
    return env._employees_by_id()["emp_2"]


def _task(env: AdaptiveProjectManagerEnv, task_id: str):
    return env._tasks_by_id()[task_id]


def test_a_rested_employee_does_no_work_and_keeps_the_task(easy_env):
    easy_env.step(BOB_ON_TASK_2)
    effort = _task(easy_env, "task_2").remaining_effort
    burnout = _bob(easy_env).burnout

    obs = easy_env.step(REST_BOB)

    assert _task(easy_env, "task_2").remaining_effort == effort
    bob = next(e for e in obs.employees if e.id == "emp_2")
    assert bob.available  # back for tomorrow
    assert bob.assigned_task_id == "task_2"
    assert "emp_2" in _task(easy_env, "task_2").assigned_employees
    assert bob.burnout == pytest.approx(max(0.0, burnout - easy_env.REST_RECOVERY_RATE))
    assert "Day off today: emp_2" in obs.message


def test_after_a_day_off_work_resumes_without_ramp_up(easy_env):
    easy_env.step(BOB_ON_TASK_2)
    easy_env.step(REST_BOB)
    effort = _task(easy_env, "task_2").remaining_effort
    easy_env.step(ProjectAction())
    # A full day of exact-skill work, no ramp-up penalty
    assert effort - _task(easy_env, "task_2").remaining_effort == pytest.approx(1.0)


def test_rest_recovers_more_than_an_idle_day(make_env):
    worked = []
    for action in (ProjectAction(), REST_BOB):
        env = make_env("easy")
        env.step(BOB_ON_TASK_2)
        env.step(BOB_ON_TASK_2)  # burnout 0.3
        env._project_state.tasks[1].assigned_employees = []
        _bob(env).assigned_task_id = None  # idle from now on
        _bob(env).workload = 0.0
        env.step(action)
        worked.append(_bob(env).burnout)
    idle, rested = worked
    assert idle == pytest.approx(0.3 - AdaptiveProjectManagerEnv.BURNOUT_RECOVERY_RATE)
    assert rested == pytest.approx(0.3 - AdaptiveProjectManagerEnv.REST_RECOVERY_RATE)
    assert rested < idle


def test_assigning_a_rested_employee_is_rejected(easy_env):
    action = ProjectAction(
        rest=["emp_2"], assignments=[Assignment(employee_id="emp_2", task_id="task_2")]
    )
    obs = easy_env.step(action)
    assert "emp_2->task_2 (employee resting today)" in obs.message
    assert _bob(easy_env).assigned_task_id is None
    assert _task(easy_env, "task_2").remaining_effort == _task(easy_env, "task_2").original_effort


def _day_cost(make_env, action: ProjectAction) -> float:
    env = make_env("easy")
    env.step(action)
    return env.get_project_state().budget_spent


def test_a_day_off_is_paid(make_env):
    assert _day_cost(make_env, REST_BOB) == pytest.approx(_day_cost(make_env, ProjectAction()))


def test_overtime_premium_only_for_staff_at_work(make_env):
    overtime = _day_cost(make_env, ProjectAction(contingency_action="request_overtime"))
    rested = _day_cost(
        make_env, ProjectAction(contingency_action="request_overtime", rest=["emp_2"])
    )
    env = make_env("easy")
    per_employee = env._task_config["daily_burn_rate"] / len(env._task_config["employees"])
    assert overtime - rested == pytest.approx(per_employee * 0.3)


def test_unknown_and_unavailable_employees_are_rejected(medium_env):
    for _ in range(6):  # Bob is off sick from day 6
        medium_env.step(ProjectAction())
    obs = medium_env.step(ProjectAction(rest=["emp_2", "nobody", "emp_1", "emp_1"]))
    assert "Rest rejected: emp_2 (employee unavailable); nobody (unknown employee)" in obs.message
    assert "Day off today: emp_1" in obs.message
    assert medium_env._resting == {"emp_1"}


def test_the_rest_rate_is_configurable(monkeypatch):
    make = TASK_REGISTRY["easy"]

    def tuned() -> Dict:
        config = make()
        config["sim_config"] = {"rest_recovery_rate": 0.4}
        return config

    monkeypatch.setitem(TASK_REGISTRY, "easy", tuned)
    env = AdaptiveProjectManagerEnv()
    env.reset(task_id="easy")
    env.step(BOB_ON_TASK_2)
    env.step(BOB_ON_TASK_2)
    env.step(BOB_ON_TASK_2)  # 0.45
    env.step(REST_BOB)
    assert _bob(env).burnout == pytest.approx(0.05)


def test_an_empty_rest_list_changes_nothing(make_env):
    a, b = make_env("hard"), make_env("hard")
    for _ in range(5):
        assert a.step(ProjectAction()).model_dump(exclude={"metadata"}) == b.step(
            ProjectAction(rest=[])
        ).model_dump(exclude={"metadata"})


# --- Exploit check: a day off pays nothing by itself ---------------------------------


def test_resting_an_idle_employee_earns_exactly_the_idle_reward(make_env):
    idle = make_env("easy").step(ProjectAction())
    rested = make_env("easy").step(ProjectAction(rest=["emp_1", "emp_2", "emp_3"]))
    assert rested.reward_breakdown == idle.reward_breakdown
    assert rested.reward == idle.reward


def test_resting_and_returning_earns_no_assignment_bonus(easy_env):
    # The employee keeps the task, so coming back is not a new assignment:
    # resting can't be cycled to re-earn the skill-match bonus.
    easy_env.step(BOB_ON_TASK_2)
    easy_env.step(REST_BOB)
    obs = easy_env.step(BOB_ON_TASK_2)
    assert obs.reward_breakdown["skill_match"] == 0.0
