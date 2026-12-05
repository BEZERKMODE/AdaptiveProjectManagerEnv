"""Tests for the scoring version reported in every observation."""

from apm_env.client import AdaptiveProjectManagerClient
from apm_env.graders import SCORING_VERSION
from apm_env.models import ProjectAction


def test_scoring_version_is_a_string():
    assert isinstance(SCORING_VERSION, str) and SCORING_VERSION


def test_every_observation_reports_the_scoring_version(make_env):
    env = make_env("easy")
    obs = env.reset(task_id="easy")
    assert obs.metadata["scoring_version"] == SCORING_VERSION
    assert obs.scoring_version == SCORING_VERSION

    while not obs.done:
        obs = env.step(ProjectAction())
        assert obs.metadata["scoring_version"] == SCORING_VERSION
        assert obs.scoring_version == SCORING_VERSION

    # The terminal observation carries both the score and the rules behind it.
    assert "final_score" in obs.metadata
    assert obs.metadata["scoring_version"] == SCORING_VERSION
    assert obs.scoring_version == SCORING_VERSION


def _round_trip(obs):
    """Serialize as the OpenEnv server does, then parse as the client does."""
    from openenv.core.env_server.serialization import serialize_observation

    payload = serialize_observation(obs)
    # The server drops metadata, so only top-level fields reach the client.
    assert "metadata" not in payload["observation"]
    client = AdaptiveProjectManagerClient.__new__(AdaptiveProjectManagerClient)
    return client._parse_result(payload).observation


def test_scoring_version_survives_http_serialization(make_env):
    env = make_env("easy")
    obs = env.reset(task_id="easy")
    assert _round_trip(obs).scoring_version == SCORING_VERSION

    while not obs.done:
        obs = env.step(ProjectAction())
    parsed = _round_trip(obs)
    assert parsed.scoring_version == SCORING_VERSION
    assert parsed.final_score == obs.final_score
