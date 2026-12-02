"""Tests for the client's parsing of server responses (plan #59)."""

import json

import pytest
from openenv.core.env_server.serialization import serialize_observation

from apm_env.client import AdaptiveProjectManagerClient
from apm_env.models import ProjectObservation
from inference import get_heuristic_action


def _heuristic(obs: ProjectObservation):
    return get_heuristic_action(
        tasks=obs.tasks,
        employees=obs.employees,
        day=obs.day,
        days_remaining=obs.days_remaining,
        average_burnout=obs.average_burnout,
    )


def _client() -> AdaptiveProjectManagerClient:
    # _parse_result needs no connection, so skip __init__.
    return AdaptiveProjectManagerClient.__new__(AdaptiveProjectManagerClient)


def _round_trip(obs: ProjectObservation):
    """Serialize as the OpenEnv server does (through JSON), then parse as the client."""
    payload = json.loads(json.dumps(serialize_observation(obs)))
    return _client()._parse_result(payload)


@pytest.mark.parametrize("task_id", ["easy", "medium", "hard"])
def test_every_observation_field_survives_the_round_trip(make_env, task_id):
    env = make_env(task_id)
    obs = env.reset(task_id=task_id)
    observations = [obs]
    while not obs.done:
        obs = env.step(_heuristic(obs))
        observations.append(obs)

    for original in observations:
        result = _round_trip(original)
        # OpenEnv's serializer drops metadata; every other field must arrive intact.
        assert result.observation.model_dump(exclude={"metadata"}) == original.model_dump(
            exclude={"metadata"}
        )
        assert result.reward == original.reward
        assert result.done == original.done

    # The terminal observation's top-level extras are the ones most easily forgotten.
    final = _round_trip(observations[-1]).observation
    assert final.done is True
    assert final.final_score is not None
    assert final.scoring_version is not None


def test_done_and_reward_come_from_the_payload_top_level(easy_env):
    payload = serialize_observation(easy_env.step(_heuristic(easy_env.reset())))
    assert "done" not in payload["observation"] and "reward" not in payload["observation"]
    payload["done"], payload["reward"] = True, 0.25

    result = _client()._parse_result(payload)

    assert result.observation.done is True and result.done is True
    assert result.observation.reward == 0.25 and result.reward == 0.25


def test_unknown_observation_keys_are_ignored(easy_env):
    """A newer server may send fields this client does not know yet."""
    payload = serialize_observation(easy_env.reset())
    payload["observation"]["field_from_a_newer_server"] = 1

    observation = _client()._parse_result(payload).observation

    assert observation.day == 0
    assert not hasattr(observation, "field_from_a_newer_server")
