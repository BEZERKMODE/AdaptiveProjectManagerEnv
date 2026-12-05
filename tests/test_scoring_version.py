"""Tests for the scoring version reported in observation metadata."""

from graders import SCORING_VERSION
from models import ProjectAction


def test_scoring_version_is_a_string():
    assert isinstance(SCORING_VERSION, str) and SCORING_VERSION


def test_every_observation_reports_the_scoring_version(make_env):
    env = make_env("easy")
    obs = env.reset(task_id="easy")
    assert obs.metadata["scoring_version"] == SCORING_VERSION

    while not obs.done:
        obs = env.step(ProjectAction())
        assert obs.metadata["scoring_version"] == SCORING_VERSION

    # The terminal observation carries both the score and the rules behind it.
    assert "final_score" in obs.metadata
    assert obs.metadata["scoring_version"] == SCORING_VERSION
