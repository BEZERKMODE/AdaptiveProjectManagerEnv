"""
Property-based tests (plan #46).

Random sequences of valid-shaped actions (assignments among the scenario's
employee and task IDs, random contingencies, escalations and days off) across every
scenario must keep the reward and the final score in bounds, keep the reward
breakdown consistent, and be fully deterministic.
"""

from typing import List

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from apm_env.models import Assignment, ProjectAction
from apm_env.server.environment import AdaptiveProjectManagerEnv
from apm_env.tasks import SHIPPED_SCENARIOS, TASK_REGISTRY

SCENARIOS = SHIPPED_SCENARIOS
CONTINGENCIES = (
    "none",
    "request_overtime",
    "hire_contractor",
    "defer_low_priority_work",
    "request_emergency_funding",
)

PROPERTY_SETTINGS = settings(
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)


def _id_pools(task_id: str):
    """Every employee and task ID that can exist in the scenario."""
    config = TASK_REGISTRY[task_id]()
    employees = [e["id"] if isinstance(e, dict) else e.id for e in config["employees"]]
    tasks = [t["id"] if isinstance(t, dict) else t.id for t in config["tasks"]]
    for event in config.get("scheduled_events", []):
        if event["type"] == "add_task":
            task = event["task"]
            tasks.append(task["id"] if isinstance(task, dict) else task.id)
    return employees + ["contractor_1"], tasks, config["total_days"]


POOLS = {task_id: _id_pools(task_id) for task_id in SCENARIOS}


def _actions(task_id: str):
    employees, tasks, total_days = POOLS[task_id]
    assignment = st.builds(
        Assignment, employee_id=st.sampled_from(employees), task_id=st.sampled_from(tasks)
    )
    action = st.builds(
        ProjectAction,
        assignments=st.lists(assignment, max_size=len(employees) + 1),
        reprioritized_tasks=st.lists(st.sampled_from(tasks), max_size=2),
        contingency_action=st.sampled_from(CONTINGENCIES),
        rest=st.lists(st.sampled_from(employees), max_size=2),
    )
    return st.lists(action, max_size=total_days)


scenario_and_actions = st.sampled_from(SCENARIOS).flatmap(
    lambda task_id: st.tuples(st.just(task_id), _actions(task_id))
)


def _run(task_id: str, actions: List[ProjectAction]):
    """Play the actions (then no-ops) until the episode ends; return every observation."""
    env = AdaptiveProjectManagerEnv()
    observations = [env.reset(task_id=task_id)]
    queue = list(actions)
    total_days = env.get_project_state().total_days
    while not observations[-1].done:
        action = queue.pop(0) if queue else ProjectAction()
        observations.append(env.step(action))
        assert len(observations) - 1 <= total_days, "episode outlived its deadline"
    return env, observations


@PROPERTY_SETTINGS
@given(scenario_and_actions)
def test_rewards_and_final_score_stay_in_bounds(case):
    task_id, actions = case
    env, observations = _run(task_id, actions)

    for obs in observations[1:]:
        terminal = obs.reward_breakdown["terminal_score"]
        if obs.done:
            # The final step adds the unclipped terminal reward
            assert terminal == pytest.approx(env.REWARD_TERMINAL_SCORE * obs.final_score)
            dense = obs.reward - terminal / env.REWARD_NORMALIZE_FACTOR
            assert -1.0 - 1e-9 <= dense <= 1.0 + 1e-9
        else:
            assert terminal == 0.0
            assert -1.0 <= obs.reward <= 1.0
        assert obs.reward == pytest.approx(env._scale_reward(obs.raw_reward, terminal=terminal))
        assert sum(obs.reward_breakdown.values()) == pytest.approx(obs.raw_reward, abs=1e-9)
        assert 0.0 <= obs.project_completion <= 1.0
        assert 0.0 <= obs.average_burnout <= 1.0

    final = observations[-1]
    assert final.done
    assert final.final_score is not None
    assert 0.0 <= final.final_score <= 1.0
    assert 0.0 <= env.get_project_state().stakeholder_satisfaction <= 1.0


@PROPERTY_SETTINGS
@given(scenario_and_actions)
def test_same_actions_give_the_same_trajectory(case):
    task_id, actions = case
    _, first = _run(task_id, actions)
    _, second = _run(task_id, actions)

    assert [o.model_dump() for o in first] == [o.model_dump() for o in second]
