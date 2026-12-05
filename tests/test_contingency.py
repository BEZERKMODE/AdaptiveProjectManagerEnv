"""Tests for the contingency-action handler registry."""

from typing import get_args

import pytest

from apm_env.models import ProjectAction
from apm_env.server.engine.contingency import CONTINGENCY_HANDLERS


def test_every_contingency_action_has_a_handler():
    actions = get_args(ProjectAction.model_fields["contingency_action"].annotation)

    assert set(CONTINGENCY_HANDLERS) == set(actions)


def test_no_contingency_changes_nothing(easy_env):
    before = easy_env.get_project_state().model_dump()

    easy_env._apply_contingency("none")

    assert easy_env.get_project_state().model_dump() == before


def test_unknown_contingency_action_raises_a_clear_error(easy_env):
    # ProjectAction rejects unknown actions; the engine must not skip one silently.
    with pytest.raises(ValueError, match="Unknown contingency action 'bribe_stakeholders'"):
        easy_env._apply_contingency("bribe_stakeholders")
