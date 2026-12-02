"""POST /step without an episode is a client error, not a 500 (follow-up to plan #75)."""

import pytest
from fastapi.testclient import TestClient

from apm_env.models import ProjectAction
from apm_env.server.app import build_app
from apm_env.server.environment import AdaptiveProjectManagerEnv, EpisodeNotStartedError

ACTION = {"assignments": [], "contingency_action": "none"}
STEP_BODY = {"action": ACTION}


@pytest.fixture(scope="module")
def client():
    # raise_server_exceptions (the default) turns any unhandled error into a
    # test failure, so a 500 can't slip through.
    return TestClient(build_app())


def test_environment_raises_episode_not_started_error():
    env = AdaptiveProjectManagerEnv()
    with pytest.raises(EpisodeNotStartedError, match=r"Call reset\(\) first") as excinfo:
        env.step(ProjectAction(**ACTION))
    assert isinstance(excinfo.value, RuntimeError)  # existing `except RuntimeError` still works
    with pytest.raises(EpisodeNotStartedError):
        env.get_project_state()


@pytest.mark.parametrize("reset_first", [False, True])
def test_http_step_is_409_pointing_at_the_websocket_api(client, reset_first):
    # Even after POST /reset: every HTTP request gets a fresh environment.
    if reset_first:
        assert client.post("/reset", json={"task_id": "easy"}).status_code == 200
    response = client.post("/step", json=STEP_BODY)
    assert response.status_code == 409
    body = response.json()
    assert "fresh environment" in body["detail"]
    assert "/ws" in body["detail"]
    assert body["websocket"] == "/ws"
    assert body["error"] == "Environment not initialized. Call reset() first."


def test_websocket_step_needs_a_reset_in_the_same_session(client):
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "step", "data": ACTION})
        reply = ws.receive_json()
        assert reply["type"] == "error"
        assert "Call reset() first" in reply["data"]["message"]

        ws.send_json({"type": "reset", "data": {"task_id": "easy"}})
        assert ws.receive_json()["type"] == "observation"
        ws.send_json({"type": "step", "data": ACTION})
        assert ws.receive_json()["type"] == "observation"
