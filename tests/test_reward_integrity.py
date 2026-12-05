"""Tests that scripted shortcuts can't farm the step reward."""

import pytest

from apm_env.models import Assignment, ProjectAction


def _assign(*pairs):
    return ProjectAction(assignments=[Assignment(employee_id=e, task_id=t) for e, t in pairs])


def _task(env, task_id):
    return next(t for t in env.get_project_state().tasks if t.id == task_id)


# One exact-skill assignment on easy day 1: +0.5 skill match - 0.25 time cost
# (raw, unscaled reward).
ONE_SKILL_MATCH_REWARD = 0.25


def test_one_skill_matched_assignment(easy_env):
    obs = easy_env.step(_assign(("emp_1", "task_1")))

    assert obs.raw_reward == pytest.approx(ONE_SKILL_MATCH_REWARD)


def test_duplicate_assignments_earn_the_skill_match_bonus_once(easy_env):
    obs = easy_env.step(_assign(*[("emp_1", "task_1")] * 10))

    assert obs.raw_reward == pytest.approx(ONE_SKILL_MATCH_REWARD)


def test_rejected_assignment_earns_no_skill_match_bonus(easy_env):
    # emp_1 has "frontend", but task_3 is blocked on task_1, so it's rejected.
    obs = easy_env.step(_assign(("emp_1", "task_3")))

    assert "emp_1->task_3 (task has unfinished dependencies)" in obs.message
    assert obs.raw_reward == pytest.approx(-0.25)  # time cost only


def test_employee_listed_on_several_tasks_earns_the_bonus_once(easy_env):
    # Only the last assignment for an employee takes effect, so only it counts.
    _task(easy_env, "task_2").required_skill = "ui_design"

    obs = easy_env.step(_assign(("emp_1", "task_1"), ("emp_1", "task_2")))

    assert obs.raw_reward == pytest.approx(ONE_SKILL_MATCH_REWARD)


def _second_step_reward(make_env, second_action):
    """Put emp_1 on task_1 on day 1, then return the reward for day 2's action."""
    env = make_env("easy")
    env.step(_assign(("emp_1", "task_1")))
    obs = env.step(second_action)
    assert _task(env, "task_1").status == "in_progress"
    return obs.raw_reward


def test_rejected_reassignment_is_not_penalized(make_env):
    baseline = _second_step_reward(make_env, ProjectAction())

    # Moving emp_1 to the blocked task_3 is rejected, so emp_1 stays on task_1.
    rejected = _second_step_reward(make_env, _assign(("emp_1", "task_3")))

    assert rejected == pytest.approx(baseline)


def test_repeated_reassignment_is_penalized_once(make_env):
    # emp_1 (no backend skill) leaves the unfinished task_1 for task_2.
    once = _second_step_reward(make_env, _assign(("emp_1", "task_2")))
    repeated = _second_step_reward(make_env, _assign(*[("emp_1", "task_2")] * 5))

    assert repeated == pytest.approx(once)


def test_accepted_reassignment_away_from_unfinished_task_is_penalized(make_env):
    baseline = _second_step_reward(make_env, ProjectAction())
    moved = _second_step_reward(make_env, _assign(("emp_1", "task_2")))

    # -0.5 reassignment penalty (raw reward).
    assert moved == pytest.approx(baseline - 0.5)


def test_restating_a_standing_assignment_earns_no_skill_match_bonus(make_env):
    # Day 2: re-sending emp_1 -> task_1 (where emp_1 already works) is accepted
    # but changes nothing, so it must be worth exactly as much as staying idle.
    baseline = _second_step_reward(make_env, ProjectAction())
    restated = _second_step_reward(make_env, _assign(("emp_1", "task_1")))

    assert restated == pytest.approx(baseline)


def test_restating_assignments_every_day_earns_nothing_extra(make_env):
    quiet, resent = make_env("easy"), make_env("easy")
    quiet.step(_assign(("emp_1", "task_1")))
    resent.step(_assign(("emp_1", "task_1")))

    for _ in range(3):
        quiet_obs = quiet.step(ProjectAction())
        resent_obs = resent.step(_assign(("emp_1", "task_1")))
        assert resent_obs.reward_breakdown["skill_match"] == 0.0
        assert resent_obs.raw_reward == pytest.approx(quiet_obs.raw_reward)


def test_assigning_an_idle_employee_earns_the_skill_match_bonus(make_env):
    # emp_1 works task_1 on day 1; on day 2 the idle emp_2 (backend) starts task_2.
    env = make_env("easy")
    env.step(_assign(("emp_1", "task_1")))

    obs = env.step(_assign(("emp_1", "task_1"), ("emp_2", "task_2")))

    assert obs.reward_breakdown["skill_match"] == pytest.approx(0.5)
