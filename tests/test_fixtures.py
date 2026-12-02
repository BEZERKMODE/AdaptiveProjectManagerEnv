"""Sanity checks for the shared fixtures in conftest.py."""

from apm_env.server.environment import AdaptiveProjectManagerEnv


def test_named_fixtures_reset_to_their_scenario(easy_env, medium_env, hard_env):
    assert easy_env.get_project_state().task_id == "easy"
    assert medium_env.get_project_state().task_id == "medium"
    assert hard_env.get_project_state().task_id == "hard"


def test_parametrized_env_is_reset(env):
    assert isinstance(env, AdaptiveProjectManagerEnv)
    state = env.get_project_state()
    assert state.day == 0
    assert state.task_id in ("easy", "medium", "hard")
