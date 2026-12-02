"""Tests that rewards and grades use each task's original priority and critical flag."""

import pytest

from apm_env.graders.base_grader import _compute_completion_score, _compute_deadline_score
from apm_env.models import Assignment, ProjectAction, ProjectState, TaskState


def _task(task_id, status="todo", **kwargs):
    return TaskState(
        id=task_id,
        required_skill="test",
        status=status,
        original_effort=2.0,
        remaining_effort=0.0 if status == "done" else 2.0,
        **kwargs,
    )


def _escalate(task):
    """What reprioritized_tasks does to a task."""
    task.priority = "critical"
    task.is_critical_path = True


def test_originals_are_recorded_at_creation():
    task = _task("t", priority="low", is_critical_path=False)
    _escalate(task)

    assert task.original_priority == "low"
    assert task.original_is_critical_path is False
    # Copies (as made for observations) keep the originals.
    copy = TaskState(**task.model_dump())
    assert copy.original_priority == "low"
    assert copy.original_is_critical_path is False


def test_completion_score_uses_original_priority():
    done = _task("done", "done", priority="low")
    todo = _task("todo", priority="high")
    state = ProjectState(tasks=[done, todo])
    before = _compute_completion_score(state)  # 1 / (1 + 3)

    _escalate(done)

    assert _compute_completion_score(state) == pytest.approx(before)
    assert before == pytest.approx(0.25)


def test_deadline_score_ignores_escalated_tasks():
    critical = _task("crit", "done", priority="high", is_critical_path=True)
    side = _task("side", priority="low", is_critical_path=False)
    state = ProjectState(day=10, total_days=10, tasks=[critical, side])
    assert _compute_deadline_score(state) == pytest.approx(0.8)

    _escalate(side)

    assert _compute_deadline_score(state) == pytest.approx(0.8)


def test_scenario_tasks_record_their_originals(env):
    for task in env.get_project_state().tasks:
        assert task.original_priority == task.priority
        assert task.original_is_critical_path == task.is_critical_path


def _finish_task_4_reward(make_env, escalate):
    """Easy: finish the medium, non-critical task_4 in one step; return the reward."""
    env = make_env("easy")
    ps = env.get_project_state()
    task_2 = next(t for t in ps.tasks if t.id == "task_2")
    task_4 = next(t for t in ps.tasks if t.id == "task_4")
    task_2.status = "done"
    task_4.remaining_effort = 0.1
    obs = env.step(
        ProjectAction(
            assignments=[Assignment(employee_id="emp_2", task_id="task_4")],
            reprioritized_tasks=["task_4"] if escalate else [],
        )
    )
    assert task_4.status == "done"
    assert task_4.priority == ("critical" if escalate else "medium")
    return obs.reward


def test_escalation_does_not_raise_the_completion_reward(make_env):
    assert _finish_task_4_reward(make_env, escalate=True) == pytest.approx(
        _finish_task_4_reward(make_env, escalate=False)
    )
