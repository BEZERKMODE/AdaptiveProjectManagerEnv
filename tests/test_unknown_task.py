"""An unknown task_id is a client error, not a 500 (plan #75)."""

import pytest
from fastapi.testclient import TestClient

from apm_env.server.app import build_app
from apm_env.server.environment import AdaptiveProjectManagerEnv
from apm_env.tasks import TASK_REGISTRY, UnknownTaskError


@pytest.fixture(scope="module")
def client():
    # raise_server_exceptions (the default) turns any unhandled error into a
    # test failure, so a 500 can't slip through.
    return TestClient(build_app())


@pytest.mark.parametrize("task_id", ["nope", "", 5, None, ["easy"]])
def test_environment_raises_unknown_task_error(task_id):
    with pytest.raises(UnknownTaskError) as excinfo:
        AdaptiveProjectManagerEnv().reset(task_id=task_id)
    assert isinstance(excinfo.value, ValueError)  # existing `except ValueError` still works
    assert excinfo.value.task_id == task_id
    assert excinfo.value.available == list(TASK_REGISTRY)


@pytest.mark.parametrize("path", ["/reset", "/web/reset"])
@pytest.mark.parametrize("task_id", ["nope", 5])
def test_http_reset_with_unknown_task_is_422(client, path, task_id):
    response = client.post(path, json={"task_id": task_id})
    assert response.status_code == 422
    body = response.json()
    assert body["task_id"] == task_id
    assert body["available"] == list(TASK_REGISTRY)
    assert body["detail"].startswith(f"Unknown task_id {task_id!r}. Available: easy, ")


def test_http_reset_with_known_task_still_works(client):
    response = client.post("/reset", json={"task_id": "Medium "})
    assert response.status_code == 200
    assert response.json()["observation"]["days_remaining"] == 18


def test_websocket_reset_with_unknown_task_is_an_error_message(client):
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "reset", "data": {"task_id": "nope"}})
        reply = ws.receive_json()
        assert reply["type"] == "error"
        assert reply["data"]["message"].startswith("Unknown task_id 'nope'. Available: easy, ")

        # The session survives the error.
        ws.send_json({"type": "reset", "data": {"task_id": "easy"}})
        assert ws.receive_json()["type"] == "observation"
