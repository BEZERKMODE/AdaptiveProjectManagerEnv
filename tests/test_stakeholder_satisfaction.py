"""Tests for stakeholder satisfaction (plan #44)."""

import pytest

from apm_env.models import ProjectAction

NO_ACTION = ProjectAction()

# Easy critical path (original_effort): task_1 (2), task_2 (3), task_3 (3), task_5 (2).


def _task(env, task_id):
    return next(t for t in env.get_project_state().tasks if t.id == task_id)


def _finish(env, *task_ids):
    for task_id in task_ids:
        task = _task(env, task_id)
        task.status = "done"
        task.remaining_effort = 0.0


def _satisfaction_change_on_day_3(env):
    """Satisfaction change over a no-op step working day 3 (expected progress 3/12)."""
    state = env.get_project_state()
    state.day = 2
    state.stakeholder_satisfaction = 0.5
    env.step(NO_ACTION)
    return state.stakeholder_satisfaction - 0.5


def test_progress_is_weighted_by_effort(easy_env):
    _finish(easy_env, "task_2")
    assert easy_env._stakeholder_progress() == pytest.approx(3 / 10)


def test_finishing_a_small_critical_task_is_not_enough_to_stay_on_schedule(easy_env):
    # 1 of 4 critical tasks is 25%, which used to count as on schedule on day 3
    # of 12, but it is only 2 of 10 effort-days.
    _finish(easy_env, "task_1")

    change = _satisfaction_change_on_day_3(easy_env)

    assert change == pytest.approx(-(3 / 12 - 2 / 10) * 0.1)


def test_finishing_a_large_critical_task_keeps_stakeholders_happy(easy_env):
    _finish(easy_env, "task_2")  # 3 of 10 effort-days

    assert _satisfaction_change_on_day_3(easy_env) == pytest.approx(0.02)


def test_escalated_tasks_do_not_join_the_tracked_critical_path(easy_env):
    _finish(easy_env, "task_2")
    before = easy_env._stakeholder_progress()

    # task_4 is not on the scenario's critical path; escalating it changes nothing.
    easy_env.step(ProjectAction(reprioritized_tasks=["task_4"]))

    assert _task(easy_env, "task_4").is_critical_path
    assert easy_env._stakeholder_progress() == pytest.approx(before)


def test_without_critical_tasks_progress_falls_back_to_all_tasks(easy_env):
    for task in easy_env.get_project_state().tasks:
        task.is_critical_path = task.original_is_critical_path = False
    _finish(easy_env, "task_4")  # 2 of 12 effort-days

    assert easy_env._stakeholder_progress() == pytest.approx(2 / 12)
    # Behind schedule on day 3 (2/12 < 3/12): satisfaction falls. It used to
    # rise by 0.02 every day whenever a scenario had no critical tasks.
    assert _satisfaction_change_on_day_3(easy_env) == pytest.approx(-(3 / 12 - 2 / 12) * 0.1)


def test_cancelled_tasks_are_out_of_scope(easy_env):
    _task(easy_env, "task_3").status = "cancelled"
    _finish(easy_env, "task_2")

    assert easy_env._stakeholder_progress() == pytest.approx(3 / 7)
