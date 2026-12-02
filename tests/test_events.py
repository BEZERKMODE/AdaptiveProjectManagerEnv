"""Tests for the scheduled-event handler registry."""

import pytest

from apm_env.models import ProjectAction, TaskState
from apm_env.server.engine.events import EVENT_HANDLERS
from apm_env.tasks.validation import EVENT_TYPES


def test_every_validated_event_type_has_a_handler():
    assert set(EVENT_HANDLERS) == set(EVENT_TYPES)


def test_unknown_event_type_raises_a_clear_error(easy_env):
    # Validation rejects unknown types at reset; a config changed afterwards
    # must still fail loudly instead of skipping the event.
    easy_env._task_config["scheduled_events"] = [{"day": 1, "type": "meteor_strike"}]

    with pytest.raises(ValueError, match="Unknown scheduled event type 'meteor_strike' on day 1"):
        easy_env.step(ProjectAction())


def test_events_on_other_days_are_not_handled(easy_env):
    easy_env._task_config["scheduled_events"] = [{"day": 2, "type": "meteor_strike"}]

    easy_env.step(ProjectAction())  # day 1: nothing to handle


# Events without a "message" report a default one instead of crashing.
@pytest.mark.parametrize(
    "event, expected",
    [
        (
            {"type": "employee_unavailable", "employee_id": "emp_2", "duration": 2},
            "Bob is unavailable for 2 days",
        ),
        (
            {"type": "task_effort_increase", "task_id": "task_2", "effort_increase": 1.5},
            "Task 'Setup Backend API' needs more effort than estimated (+1.5 effort)",
        ),
        (
            {
                "type": "add_task",
                "task": TaskState(
                    id="task_9",
                    name="Hotfix",
                    required_skill="backend",
                    original_effort=1,
                    remaining_effort=1,
                ).model_dump(),
            },
            "New task added: 'Hotfix'",
        ),
        (
            {
                "type": "burnout_check",
                "threshold": 0.0,
                "affected_skills": ["testing"],
                "productivity_penalty": 0.5,
                "duration": 3,
            },
            "High team burnout is reducing productivity (for 3 days)",
        ),
    ],
    ids=lambda v: v["type"] if isinstance(v, dict) else None,
)
def test_event_without_message_reports_a_default(easy_env, event, expected):
    if event["type"] == "burnout_check":
        # Make the team tired enough for the check to trigger
        for emp in easy_env._project_state.employees:
            emp.burnout = 0.5
    easy_env._task_config["scheduled_events"] = [{"day": 1, **event}]

    obs = easy_env.step(ProjectAction())

    assert expected in obs.message
