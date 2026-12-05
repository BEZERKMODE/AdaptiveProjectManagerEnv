"""Tests for how task statuses count as resolved, remaining, blocked or deferred."""

import pytest

from graders.base_grader import _compute_completion_score, _compute_deadline_score
from models import Assignment, ProjectAction, ProjectState, TaskState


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


# --- #20: cancelled tasks are left out of scoring ----------------------------


def _scored_task(task_id, status, priority="critical"):
    return TaskState(
        id=task_id,
        required_skill="backend",
        priority=priority,
        status=status,
        is_critical_path=True,
        original_effort=2.0,
        remaining_effort=0.0,
    )


def test_cancelled_alternative_does_not_lower_completion_or_deadline_score():
    state = ProjectState(
        day=10,
        total_days=20,
        tasks=[
            _scored_task("build", "cancelled"),
            _scored_task("buy", "done"),
            _scored_task("other", "done", priority="high"),
        ],
    )

    assert _compute_completion_score(state) == 1.0
    assert _compute_deadline_score(state) == pytest.approx(0.8 + 0.2)


def test_cancelled_critical_task_does_not_cost_satisfaction_or_reward(easy_env):
    _finish_all_but_cancel(easy_env, "task_5")  # critical-path task
    state = easy_env.get_project_state()
    state.day = state.total_days - 1  # late in the project: overdue penalty applies
    state.stakeholder_satisfaction = 0.5

    obs = easy_env.step(ProjectAction())

    # Critical path fully resolved: satisfaction recovers instead of dropping
    assert state.stakeholder_satisfaction == pytest.approx(0.52)
    # Only the daily time cost; no overdue-critical penalty for the cancelled task
    assert obs.reward == pytest.approx(
        -easy_env.PENALTY_TIME_COST / easy_env.REWARD_NORMALIZE_FACTOR
    )


# --- #21: cancelled tasks don't hide a deadlock ------------------------------


def test_deadlock_detected_when_only_cancelled_and_blocked_tasks_remain(easy_env):
    _task(easy_env, "task_1").status = "cancelled"
    _task(easy_env, "task_2").status = "done"
    # task_3 and task_4 wait on each other, so nothing can ever proceed.
    _task(easy_env, "task_3").dependencies = ["task_4"]
    _task(easy_env, "task_4").dependencies = ["task_3"]
    for task_id in ("task_3", "task_4", "task_5"):
        _task(easy_env, task_id).status = "blocked"

    obs = easy_env.step(ProjectAction())

    assert obs.done
    assert "deadlock" in obs.message.lower()


# --- #22: task "blocked" status follows dependencies --------------------------


def test_tasks_with_unmet_dependencies_start_blocked(hard_env):
    obs = hard_env._create_observation()

    blocked = {t.id for t in obs.tasks if t.status == "blocked"}
    with_deps = {t.id for t in obs.tasks if t.dependencies}
    assert blocked == with_deps
    assert obs.blocked_tasks == 13
    assert all(t.status == "todo" for t in obs.tasks if not t.dependencies)


def test_completing_a_dependency_unblocks_and_rewards(easy_env):
    _task(easy_env, "task_1").remaining_effort = 0.1

    obs = easy_env.step(
        ProjectAction(assignments=[Assignment(employee_id="emp_1", task_id="task_1")])
    )

    assert _task(easy_env, "task_1").status == "done"
    assert _task(easy_env, "task_3").status == "todo"
    assert _task(easy_env, "task_5").status == "blocked"  # still waits on task_3/task_4
    # 5 (critical task) + 1 (unblocked task_3) + 1.5 * 2 (task_3, task_5 downstream)
    # + 0.5 (skill match) - 0.25 (time cost), normalized by 10
    assert obs.reward == pytest.approx(0.925)


def test_task_added_mid_project_with_unmet_dependencies_is_blocked(hard_env):
    while hard_env.get_project_state().day < 9:
        obs = hard_env.step(ProjectAction())

    audit = _task(hard_env, "task_17")  # depends on the unfinished auth tasks
    assert audit.status == "blocked"
    assert obs.blocked_tasks == sum(1 for t in obs.tasks if t.status == "blocked")


def test_starting_a_formerly_blocked_task_pays_its_fixed_cost(hard_env):
    for task_id in ("task_1", "task_2", "task_4", "task_6"):
        task = _task(hard_env, task_id)
        task.status, task.remaining_effort = "done", 0.0
    buy_auth = _task(hard_env, "task_15")
    assert buy_auth.status == "blocked"  # synced at reset, before task_6 was finished
    state = hard_env.get_project_state()
    spent_before = state.budget_spent

    hard_env.step(ProjectAction(assignments=[Assignment(employee_id="emp_2", task_id="task_15")]))

    assert buy_auth.status in ("in_progress", "done")
    daily_burn = hard_env._task_config["daily_burn_rate"]
    assert state.budget_spent - spent_before == pytest.approx(buy_auth.fixed_cost + daily_burn)
