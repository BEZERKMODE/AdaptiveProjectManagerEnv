"""Tests for the per-mechanic random streams."""

import random

from apm_env.models import Assignment, ProjectAction
from apm_env.server.engine.base import stream_rng
from apm_env.server.environment import AdaptiveProjectManagerEnv


def test_stream_derivation_is_stable():
    # Pinned: the derivation (SHA-256 of "<seed>:<stream>") must not change
    # silently, or every scenario's random draws change with it.
    assert stream_rng(42, "effort").random() == 0.7967404719328083
    assert stream_rng(42, "tech_debt").random() == 0.3679941950237461


def test_streams_differ_by_name_and_seed():
    draws = {
        (seed, name): stream_rng(seed, name).random()
        for seed in (42, 1337)
        for name in ("effort", "tech_debt")
    }
    assert len(set(draws.values())) == len(draws)
    # Not just the scenario seed itself
    assert stream_rng(42, "effort").random() != random.Random(42).random()


def _start_task_2(env):
    """
    Start easy's task_2 (backend, Bob) and return its remaining effort.

    The day's work is the same every time, so this differs between runs only
    if the effort multiplier drawn when the task started does.
    """
    env.step(ProjectAction(assignments=[Assignment(employee_id="emp_2", task_id="task_2")]))
    return env._tasks_by_id()["task_2"].remaining_effort


def test_effort_draws_are_reproducible(make_env):
    assert _start_task_2(make_env("easy")) == _start_task_2(make_env("easy"))


def test_tech_debt_draws_do_not_shift_effort_draws(make_env):
    undisturbed = make_env("easy")
    disturbed = make_env("easy")
    for _ in range(5):
        disturbed._tech_debt_rng.random()

    assert _start_task_2(disturbed) == _start_task_2(undisturbed)


def test_effort_draws_do_not_shift_tech_debt_draws(make_env):
    undisturbed = make_env("medium")
    disturbed = make_env("medium")
    for _ in range(5):
        disturbed._effort_rng.random()

    assert disturbed._tech_debt_rng.random() == undisturbed._tech_debt_rng.random()


def test_reset_restarts_the_streams(make_env):
    env = make_env("easy")
    first = _start_task_2(env)
    env.reset(task_id="easy")
    assert _start_task_2(env) == first


def test_streams_follow_the_scenario_seed():
    env = AdaptiveProjectManagerEnv()
    env.reset(task_id="medium")
    expected = stream_rng(1337, "effort").uniform(
        env.EFFORT_UNCERTAINTY_MIN, env.EFFORT_UNCERTAINTY_MAX
    )
    assert env._effort_rng.uniform(env.EFFORT_UNCERTAINTY_MIN, env.EFFORT_UNCERTAINTY_MAX) == (
        expected
    )
