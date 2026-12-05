"""Tests that scripted shortcuts can't farm the step reward."""

import pytest

from models import Assignment, ProjectAction


def _assign(*pairs):
    return ProjectAction(assignments=[Assignment(employee_id=e, task_id=t) for e, t in pairs])


def _task(env, task_id):
    return next(t for t in env.get_project_state().tasks if t.id == task_id)


# One exact-skill assignment on easy day 1: (+0.5 skill match - 0.25 time cost) / 10.
ONE_SKILL_MATCH_REWARD = 0.025


def test_one_skill_matched_assignment(easy_env):
    obs = easy_env.step(_assign(("emp_1", "task_1")))

    assert obs.reward == pytest.approx(ONE_SKILL_MATCH_REWARD)


def test_duplicate_assignments_earn_the_skill_match_bonus_once(easy_env):
    obs = easy_env.step(_assign(*[("emp_1", "task_1")] * 10))

    assert obs.reward == pytest.approx(ONE_SKILL_MATCH_REWARD)


def test_rejected_assignment_earns_no_skill_match_bonus(easy_env):
    # emp_1 has "frontend", but task_3 is blocked on task_1, so it's rejected.
    obs = easy_env.step(_assign(("emp_1", "task_3")))

    assert "emp_1->task_3 (task has unfinished dependencies)" in obs.message
    assert obs.reward == pytest.approx(-0.025)  # time cost only


def test_employee_listed_on_several_tasks_earns_the_bonus_once(easy_env):
    # Only the last assignment for an employee takes effect, so only it counts.
    _task(easy_env, "task_2").required_skill = "ui_design"

    obs = easy_env.step(_assign(("emp_1", "task_1"), ("emp_1", "task_2")))

    assert obs.reward == pytest.approx(ONE_SKILL_MATCH_REWARD)
