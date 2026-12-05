"""Tests for the per-component reward breakdown (plan #43)."""

import pytest

from apm_env.client import AdaptiveProjectManagerClient
from apm_env.models import Assignment, ProjectAction
from apm_env.server.environment import AdaptiveProjectManagerEnv
from inference import get_heuristic_action

COMPONENTS = (
    "completion",
    "unblock",
    "critical_path_bonus",
    "skill_match",
    "time_cost",
    "overdue",
    "burnout",
    "reassignment",
    "terminal_score",
)


def _task(env, task_id):
    return next(t for t in env.get_project_state().tasks if t.id == task_id)


def _assign(*pairs):
    return ProjectAction(assignments=[Assignment(employee_id=e, task_id=t) for e, t in pairs])


def test_reset_reports_an_all_zero_breakdown(easy_env):
    obs = easy_env.reset(task_id="easy")

    assert tuple(obs.reward_breakdown) == COMPONENTS
    assert set(obs.reward_breakdown.values()) == {0.0}
    assert obs.metadata["reward_breakdown"] == obs.reward_breakdown


def test_breakdown_of_a_completion_that_unblocks_work(easy_env):
    _task(easy_env, "task_1").remaining_effort = 0.1

    obs = easy_env.step(_assign(("emp_1", "task_1")))

    assert obs.reward_breakdown == {
        "completion": 5.0,  # critical task
        "unblock": 1.0,  # task_3
        "critical_path_bonus": 3.0,  # 1.5 x (task_3, task_5)
        "skill_match": 0.5,
        "time_cost": -0.25,
        "overdue": 0.0,
        "burnout": 0.0,
        "reassignment": 0.0,
        "terminal_score": 0.0,  # not the final step
    }
    assert obs.raw_reward == pytest.approx(9.25)
    assert obs.metadata["reward_breakdown"] == obs.reward_breakdown


def test_breakdown_reports_penalties_as_negative_components(easy_env):
    easy_env.step(_assign(("emp_1", "task_1")))
    state = easy_env.get_project_state()
    for emp in state.employees:
        emp.burnout = 0.9
    _task(easy_env, "task_5").deadline_day = 1  # critical path, now overdue

    obs = easy_env.step(_assign(("emp_1", "task_2")))  # leaves task_1 unfinished

    breakdown = obs.reward_breakdown
    assert breakdown["overdue"] == -3.0
    assert breakdown["reassignment"] == -0.5
    assert breakdown["burnout"] < 0
    assert breakdown["time_cost"] == -0.25
    assert sum(breakdown.values()) == pytest.approx(obs.raw_reward)


@pytest.mark.parametrize("task_id", ("easy", "medium", "hard"))
def test_breakdown_sums_to_the_raw_reward_every_step(task_id):
    env = AdaptiveProjectManagerEnv()
    obs = env.reset(task_id=task_id)
    while not obs.done:
        obs = env.step(
            get_heuristic_action(
                tasks=obs.tasks,
                employees=obs.employees,
                day=obs.day,
                days_remaining=obs.days_remaining,
                average_burnout=obs.average_burnout,
            )
        )
        assert tuple(obs.reward_breakdown) == COMPONENTS
        assert sum(obs.reward_breakdown.values()) == pytest.approx(obs.raw_reward, abs=1e-9)


def test_breakdown_survives_http_serialization(easy_env):
    from openenv.core.env_server.serialization import serialize_observation

    _task(easy_env, "task_1").remaining_effort = 0.1
    obs = easy_env.step(_assign(("emp_1", "task_1")))
    client = AdaptiveProjectManagerClient.__new__(AdaptiveProjectManagerClient)
    parsed = client._parse_result(serialize_observation(obs)).observation

    assert parsed.reward_breakdown == obs.reward_breakdown


@pytest.mark.parametrize("task_id", ("easy", "medium", "hard"))
def test_only_the_final_step_pays_the_terminal_reward(task_id):
    env = AdaptiveProjectManagerEnv()
    obs = env.reset(task_id=task_id)
    while not obs.done:
        obs = env.step(
            get_heuristic_action(
                tasks=obs.tasks,
                employees=obs.employees,
                day=obs.day,
                days_remaining=obs.days_remaining,
                average_burnout=obs.average_burnout,
            )
        )
        if not obs.done:
            assert obs.reward_breakdown["terminal_score"] == 0.0
    assert obs.reward_breakdown["terminal_score"] == pytest.approx(
        env.REWARD_TERMINAL_SCORE * obs.final_score
    )
    # Stepping a finished episode pays nothing more
    assert env.step(ProjectAction()).reward_breakdown["terminal_score"] == 0.0
