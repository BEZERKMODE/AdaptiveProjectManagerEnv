"""Tests for burnout build-up and recovery."""

import pytest

from apm_env.models import ProjectAction
from apm_env.server.environment import AdaptiveProjectManagerEnv

NO_ACTION = ProjectAction()


def _emp(env, emp_id):
    return next(e for e in env.get_project_state().employees if e.id == emp_id)


def test_unavailable_employee_recovers_from_burnout(medium_env):
    """Bob (emp_2) is off sick on days 6-7 of medium and should rest while away."""
    bob = _emp(medium_env, "emp_2")
    bob.burnout = 0.5

    while medium_env.get_project_state().day < 6:
        medium_env.step(NO_ACTION)
    assert bob.available is False
    burnout_before = bob.burnout

    medium_env.step(NO_ACTION)  # day 7, still away

    assert bob.burnout == pytest.approx(
        burnout_before - AdaptiveProjectManagerEnv.BURNOUT_RECOVERY_RATE
    )
