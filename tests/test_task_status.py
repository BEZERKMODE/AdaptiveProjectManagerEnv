"""Tests for how task statuses count as resolved, remaining, blocked or deferred."""

import pytest

from apm_env.graders.base_grader import _compute_completion_score, _compute_deadline_score
from apm_env.models import Assignment, ProjectAction, ProjectState, TaskState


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
    state.day = state.total_days - 1
    _task(easy_env, "task_5").deadline_day = 1  # would be overdue if it weren't cancelled
    state.stakeholder_satisfaction = 0.5

    obs = easy_env.step(ProjectAction())

    # Critical path fully resolved: satisfaction recovers instead of dropping
    assert state.stakeholder_satisfaction == pytest.approx(0.52)
    # Only the daily time cost (plus the final step's terminal reward); no
    # overdue-critical penalty for the cancelled task
    assert obs.raw_reward - obs.reward_breakdown["terminal_score"] == pytest.approx(
        -easy_env.PENALTY_TIME_COST
    )
    assert obs.reward_breakdown["overdue"] == 0.0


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
    # + 0.5 (skill match) - 0.25 (time cost)
    assert obs.raw_reward == pytest.approx(9.25)
    assert obs.reward == pytest.approx(9.25 / easy_env.REWARD_NORMALIZE_FACTOR)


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


# --- #23: deferred tasks stay deferred ---------------------------------------

DEFER = ProjectAction(contingency_action="defer_low_priority_work")


def test_defer_marks_low_priority_tasks_deferred_even_if_blocked(medium_env):
    low = _task(medium_env, "task_9")
    assert low.priority == "low" and low.status == "blocked"  # waits on task_8

    medium_env.step(DEFER)

    assert low.status == "deferred"


def test_deferred_task_is_not_unblocked_when_its_dependency_finishes(medium_env):
    medium_env.step(DEFER)
    dependency = _task(medium_env, "task_8")
    dependency.status, dependency.remaining_effort = "done", 0.0

    obs = medium_env.step(ProjectAction())

    assert _task(medium_env, "task_9").status == "deferred"
    assert obs.blocked_tasks == sum(1 for t in obs.tasks if t.status == "blocked")


def test_deferred_task_cannot_be_restarted_by_assignment(medium_env):
    medium_env.step(DEFER)
    dependency = _task(medium_env, "task_8")
    dependency.status, dependency.remaining_effort = "done", 0.0
    worker = medium_env.get_project_state().employees[0]

    medium_env.step(
        ProjectAction(assignments=[Assignment(employee_id=worker.id, task_id="task_9")])
    )

    assert _task(medium_env, "task_9").status == "deferred"
    assert worker.assigned_task_id is None


def test_deferring_in_progress_work_frees_its_employee(medium_env):
    low = _task(medium_env, "task_9")
    low.dependencies = []
    worker = medium_env.get_project_state().employees[0]
    medium_env.step(
        ProjectAction(assignments=[Assignment(employee_id=worker.id, task_id="task_9")])
    )
    assert low.status == "in_progress"

    medium_env.step(DEFER)

    assert low.status == "deferred"
    assert low.assigned_employees == []
    assert worker.assigned_task_id is None
    assert worker.workload == 0.0


def test_cancelled_task_cannot_be_restarted_by_assignment(easy_env):
    cancelled = _task(easy_env, "task_1")
    cancelled.status, cancelled.remaining_effort = "cancelled", 0.0

    easy_env.step(ProjectAction(assignments=[Assignment(employee_id="emp_1", task_id="task_1")]))

    assert cancelled.status == "cancelled"
    assert "task_1" not in easy_env.get_project_state().completed_tasks


# --- #24: deferred tasks end the episode but still count as undelivered -------


def _defer_and_finish_the_rest(env):
    """Defer the low-priority work, then mark every other task done."""
    env.step(DEFER)
    for task in env.get_project_state().tasks:
        if task.status != "deferred":
            task.status, task.remaining_effort = "done", 0.0


def test_episode_ends_when_only_deferred_work_remains(medium_env):
    _defer_and_finish_the_rest(medium_env)

    obs = medium_env.step(ProjectAction())

    assert obs.done
    assert "deferred" in obs.message.lower()
    assert obs.final_score is not None


def test_deferred_work_still_counts_as_undelivered(medium_env):
    _defer_and_finish_the_rest(medium_env)
    obs = medium_env.step(ProjectAction())
    state = medium_env.get_project_state()

    deferred = _task(medium_env, "task_9")
    total_effort = sum(t.original_effort for t in state.tasks)
    assert obs.project_completion == pytest.approx(1 - deferred.original_effort / total_effort)
    assert _compute_completion_score(state) < 1.0


def test_deferring_does_not_raise_the_completion_score(medium_env):
    """Deferring is a scope cut, not free credit: it scores like leaving the work undone."""
    _defer_and_finish_the_rest(medium_env)
    state = medium_env.get_project_state()
    deferred_score = _compute_completion_score(state)

    _task(medium_env, "task_9").status = "todo"
    assert _compute_completion_score(state) == pytest.approx(deferred_score)
