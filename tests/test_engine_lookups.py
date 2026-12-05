"""Tests for the id lookups the simulation engine uses instead of linear scans."""

from apm_env.models import TaskState
from apm_env.server.engine.base import index_by_id


def _task(task_id, name):
    return TaskState(
        id=task_id,
        name=name,
        description="",
        required_skill="backend",
        original_effort=1.0,
        remaining_effort=1.0,
        priority="medium",
    )


def test_index_by_id_keeps_the_first_item_like_a_linear_search():
    first, second = _task("t", "first"), _task("t", "second")

    assert index_by_id([first, second])["t"] is first


def test_task_index_sees_tasks_added_during_the_episode(easy_env):
    bug = _task("bug_x", "[BUG] x")
    easy_env.get_project_state().tasks.append(bug)

    assert easy_env._tasks_by_id()["bug_x"] is bug


def test_downstream_count_follows_the_dependency_chain(easy_env):
    # easy: task_3 depends on task_1, and task_5 on task_3 (and task_4).
    assert easy_env._count_downstream_blocked("task_1") == 2
    assert easy_env._count_downstream_blocked("task_2") == 2  # task_4, task_5
    assert easy_env._count_downstream_blocked("task_5") == 0


def test_downstream_count_skips_resolved_tasks(easy_env):
    tasks = easy_env._tasks_by_id()
    tasks["task_3"].status = "deferred"

    # task_5 is only reachable from task_1 through the deferred task_3.
    assert easy_env._count_downstream_blocked("task_1") == 0
