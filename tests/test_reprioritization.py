"""Tests for the per-episode limit on escalating tasks to critical."""

from apm_env.models import ProjectAction
from apm_env.server.environment import AdaptiveProjectManagerEnv

LIMIT = AdaptiveProjectManagerEnv.MAX_REPRIORITIZATIONS


def _escalate(*task_ids):
    return ProjectAction(reprioritized_tasks=list(task_ids))


def _task(env, task_id):
    return next(t for t in env.get_project_state().tasks if t.id == task_id)


def _escalated(env, original):
    return [t.id for t in env.get_project_state().tasks if t.priority != original[t.id]]


def _priorities(env):
    return {t.id: t.priority for t in env.get_project_state().tasks}


def test_limit_is_small_but_useful():
    assert 1 <= LIMIT < 9


def test_escalating_every_task_is_capped(medium_env):
    original = _priorities(medium_env)
    all_ids = [t.id for t in medium_env.get_project_state().tasks]

    obs = medium_env.step(_escalate(*all_ids))

    escalated = _escalated(medium_env, original)
    assert len(escalated) == LIMIT
    for task_id in escalated:
        assert _task(medium_env, task_id).priority == "critical"
        assert _task(medium_env, task_id).is_critical_path
    assert "escalation limit" in obs.message


def test_limit_spans_the_whole_episode(medium_env):
    original = _priorities(medium_env)
    candidates = [t for t, p in original.items() if p != "critical"]

    for task_id in candidates:
        medium_env.step(_escalate(task_id))

    assert len(_escalated(medium_env, original)) == LIMIT


def test_noop_escalations_do_not_use_the_limit(medium_env):
    original = _priorities(medium_env)
    already_critical = [t for t, p in original.items() if p == "critical"]

    # Already-critical tasks, unknown IDs and repeats change nothing.
    medium_env.step(_escalate(*already_critical, "task_99", "task_9", "task_9", "task_9"))
    medium_env.step(_escalate(*[t for t, p in original.items() if p != "critical"]))

    assert len(_escalated(medium_env, original)) == LIMIT


def test_resolved_tasks_cannot_be_escalated(medium_env):
    _task(medium_env, "task_7").status = "done"
    _task(medium_env, "task_9").status = "deferred"

    obs = medium_env.step(_escalate("task_7", "task_9"))

    assert _task(medium_env, "task_7").priority == "medium"
    assert _task(medium_env, "task_9").priority == "low"
    assert "task_7 (task is done)" in obs.message
    assert "task_9 (task is deferred)" in obs.message
