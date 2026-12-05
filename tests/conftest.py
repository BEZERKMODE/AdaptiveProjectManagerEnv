"""Shared pytest fixtures for the Adaptive Project Manager environment."""

from typing import Callable

import pytest

from apm_env.server.environment import AdaptiveProjectManagerEnv

TASK_IDS = ("easy", "medium", "hard")


@pytest.fixture
def make_env() -> Callable[[str], AdaptiveProjectManagerEnv]:
    """Factory that returns a fresh environment already reset to ``task_id``."""

    def _make(task_id: str = "easy") -> AdaptiveProjectManagerEnv:
        env = AdaptiveProjectManagerEnv()
        env.reset(task_id=task_id)
        return env

    return _make


@pytest.fixture
def easy_env(make_env) -> AdaptiveProjectManagerEnv:
    """A fresh environment reset to the easy scenario."""
    return make_env("easy")


@pytest.fixture
def medium_env(make_env) -> AdaptiveProjectManagerEnv:
    """A fresh environment reset to the medium scenario."""
    return make_env("medium")


@pytest.fixture
def hard_env(make_env) -> AdaptiveProjectManagerEnv:
    """A fresh environment reset to the hard scenario."""
    return make_env("hard")


@pytest.fixture(params=TASK_IDS)
def env(request, make_env) -> AdaptiveProjectManagerEnv:
    """A fresh environment, parametrized over every scenario."""
    return make_env(request.param)
