"""Tests for how task statuses count as resolved, remaining, blocked or deferred."""

from models import ProjectAction


def _task(env, task_id):
    return next(t for t in env.get_project_state().tasks if t.id == task_id)


def _finish_all_but_cancel(env, cancelled_id):
    """Mark every task done except ``cancelled_id``, which is cancelled."""
    for task in env.get_project_state().tasks:
        task.status, task.remaining_effort = "done", 0.0
    _task(env, cancelled_id).status = "cancelled"


# --- #18: cancelled tasks count as resolved for "all tasks done" -------------


def test_episode_ends_when_remaining_tasks_are_done_or_cancelled(easy_env):
    _finish_all_but_cancel(easy_env, "task_5")

    obs = easy_env.step(ProjectAction())

    assert obs.done
    assert "All tasks completed!" in obs.message


# --- #19: cancelled tasks are left out of the observation's progress metrics --


def test_cancelled_task_is_left_out_of_progress_metrics(easy_env):
    _finish_all_but_cancel(easy_env, "task_5")  # critical-path task
    _task(easy_env, "task_5").deadline_day = 1

    obs = easy_env.step(ProjectAction())

    assert obs.project_completion == 1.0
    assert obs.critical_path_progress == 1.0
    assert obs.overdue_tasks == 0
