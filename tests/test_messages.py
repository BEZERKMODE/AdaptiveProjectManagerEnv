"""Tests for the observation messages the environment sends."""

import pytest

from apm_env.models import Assignment, ProjectAction
from apm_env.server.environment import AdaptiveProjectManagerEnv
from inference import get_heuristic_action

# Cycle through every contingency so all their messages are produced.
CONTINGENCIES = [
    "request_overtime",
    "hire_contractor",
    "defer_low_priority_work",
    "request_emergency_funding",
    "none",
]


def _run_episode(env, task_id):
    """Play a full episode, mixing the heuristic with every kind of action."""
    obs = env.reset(task_id=task_id)
    messages = [obs.message]
    while not obs.done:
        action = get_heuristic_action(
            tasks=obs.tasks,
            employees=obs.employees,
            day=obs.day,
            days_remaining=obs.days_remaining,
            average_burnout=obs.average_burnout,
        )
        action = ProjectAction(
            # A rejected assignment, so the rejection message is produced too
            assignments=[*action.assignments, Assignment(employee_id="nobody", task_id="task_1")],
            contingency_action=CONTINGENCIES[obs.day % len(CONTINGENCIES)],
        )
        obs = env.step(action)
        messages.append(obs.message)
    return messages


@pytest.mark.parametrize("task_id", ["easy", "medium", "hard"])
def test_messages_are_plain_ascii(monkeypatch, task_id):
    # Make every solo completion spawn a technical-debt bug so that message shows up.
    monkeypatch.setattr(AdaptiveProjectManagerEnv, "TECH_DEBT_QUALITY_THRESHOLD", 2.0)

    messages = _run_episode(AdaptiveProjectManagerEnv(), task_id)

    for message in messages:
        assert message.isascii(), message


def test_technical_debt_message_is_plain_ascii(monkeypatch, medium_env):
    # Make every solo completion spawn a technical-debt bug.
    monkeypatch.setattr(AdaptiveProjectManagerEnv, "TECH_DEBT_QUALITY_THRESHOLD", 2.0)
    action = ProjectAction(assignments=[Assignment(employee_id="emp_1", task_id="task_1")])

    messages = [medium_env.step(action).message for _ in range(10)]

    bug_messages = [m for m in messages if "Bug discovered" in m]
    assert bug_messages
    assert all(m.isascii() for m in bug_messages), bug_messages
