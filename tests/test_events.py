"""Tests for the scheduled-event handler registry."""

import pytest

from models import ProjectAction
from server.engine.events import EVENT_HANDLERS
from tasks.validation import EVENT_TYPES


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
