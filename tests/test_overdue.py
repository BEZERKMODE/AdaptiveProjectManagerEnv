"""Tests for overdue tasks: the observation count and the reward penalty."""

import pytest

from apm_env.models import ProjectAction

NO_ACTION = ProjectAction()


def _task(env, task_id):
    return next(t for t in env.get_project_state().tasks if t.id == task_id)


def _reward(env, raw):
    return pytest.approx(raw / env.REWARD_NORMALIZE_FACTOR)


def test_no_overdue_penalty_late_in_the_project_without_deadlines(easy_env):
    """Unfinished critical tasks aren't overdue before the project deadline."""
    easy_env.get_project_state().day = 9  # the next step works day 10 of 12 (> 80%)

    obs = easy_env.step(NO_ACTION)

    assert obs.overdue_tasks == 0
    assert obs.reward == _reward(easy_env, -easy_env.PENALTY_TIME_COST)


def test_critical_task_past_its_deadline_is_overdue_and_penalised(easy_env):
    _task(easy_env, "task_5").deadline_day = 2  # critical path

    obs = easy_env.step(NO_ACTION)  # day 1
    assert obs.overdue_tasks == 0
    obs = easy_env.step(NO_ACTION)  # day 2: deadline day itself is still on time
    assert obs.overdue_tasks == 0
    assert obs.reward == _reward(easy_env, -easy_env.PENALTY_TIME_COST)

    obs = easy_env.step(NO_ACTION)  # day 3: overdue
    assert obs.overdue_tasks == 1
    assert obs.reward == _reward(
        easy_env, -easy_env.PENALTY_TIME_COST - easy_env.PENALTY_OVERDUE_CRITICAL
    )


def test_non_critical_task_past_deadline_counts_but_is_not_penalised(easy_env):
    _task(easy_env, "task_4").deadline_day = 1  # not on the critical path

    easy_env.step(NO_ACTION)
    obs = easy_env.step(NO_ACTION)

    assert obs.overdue_tasks == 1
    assert obs.reward == _reward(easy_env, -easy_env.PENALTY_TIME_COST)


def test_resolved_task_past_its_deadline_is_not_overdue(easy_env):
    task = _task(easy_env, "task_1")
    task.deadline_day = 1
    task.status, task.remaining_effort = "done", 0.0
    task.is_critical_path = True

    easy_env.step(NO_ACTION)
    obs = easy_env.step(NO_ACTION)

    assert obs.overdue_tasks == 0
