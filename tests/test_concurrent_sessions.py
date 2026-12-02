"""Tests for the configurable concurrent-session limit and session isolation (plan #61)."""

import json
from typing import Optional

import pytest
from fastapi.testclient import TestClient

from apm_env.models import Assignment, ProjectAction
from apm_env.server.app import (
    DEFAULT_MAX_CONCURRENT_ENVS,
    MAX_CONCURRENT_ENVS_VAR,
    build_app,
    max_concurrent_envs_from_env,
)
from apm_env.server.environment import AdaptiveProjectManagerEnv


def _work(employee_id: str, task_id: str) -> ProjectAction:
    return ProjectAction(assignments=[Assignment(employee_id=employee_id, task_id=task_id)])


# --- Reading the limit -------------------------------------------------------


@pytest.mark.parametrize(
    "environ", [{}, {MAX_CONCURRENT_ENVS_VAR: ""}, {MAX_CONCURRENT_ENVS_VAR: " "}]
)
def test_limit_defaults_to_one_session(environ):
    assert max_concurrent_envs_from_env(environ) == DEFAULT_MAX_CONCURRENT_ENVS == 1


@pytest.mark.parametrize("raw, expected", [("1", 1), ("4", 4), (" 16 ", 16)])
def test_limit_is_read_from_the_variable(raw, expected):
    assert max_concurrent_envs_from_env({MAX_CONCURRENT_ENVS_VAR: raw}) == expected


@pytest.mark.parametrize("raw", ["0", "-2", "two", "1.5", "4x"])
def test_invalid_limit_is_rejected(raw):
    with pytest.raises(ValueError, match=MAX_CONCURRENT_ENVS_VAR):
        max_concurrent_envs_from_env({MAX_CONCURRENT_ENVS_VAR: raw})


def test_limit_uses_the_process_environment(monkeypatch):
    monkeypatch.setenv(MAX_CONCURRENT_ENVS_VAR, "3")
    assert max_concurrent_envs_from_env() == 3


# --- Isolation between environment instances --------------------------------


@pytest.mark.parametrize("task_id", ["easy", "medium", "hard"])
def test_two_environment_instances_do_not_share_state(task_id):
    first, second = AdaptiveProjectManagerEnv(), AdaptiveProjectManagerEnv()
    first.reset(task_id=task_id)
    second.reset(task_id=task_id)
    untouched = second.get_project_state().model_dump()

    # Play the first episode to the end (events, bugs, contingencies and all)
    # while the second, on the same scenario, does nothing.
    obs = first.step(_work("emp_1", "task_1"))
    while not obs.done:
        obs = first.step(ProjectAction(contingency_action="request_overtime"))

    assert second.get_project_state().model_dump() == untouched
    assert second.state.step_count == 0
    # A fresh episode of the same scenario still starts from the scenario file.
    third = AdaptiveProjectManagerEnv()
    third.reset(task_id=task_id)
    assert third.get_project_state().model_dump() == untouched


# --- Isolation between server sessions --------------------------------------


def _send(ws, message_type: str, data: Optional[dict] = None) -> dict:
    message = {"type": message_type} if data is None else {"type": message_type, "data": data}
    ws.send_text(json.dumps(message))
    return json.loads(ws.receive_text())


def test_two_websocket_sessions_stay_isolated(monkeypatch):
    monkeypatch.setenv(MAX_CONCURRENT_ENVS_VAR, "2")
    client = TestClient(build_app())

    with client.websocket_connect("/ws") as ws_a, client.websocket_connect("/ws") as ws_b:
        a = _send(ws_a, "reset", {"task_id": "easy"})
        b = _send(ws_b, "reset", {"task_id": "hard"})
        assert a["type"] == b["type"] == "observation"
        hard_start = b["data"]["observation"]

        step = _work("emp_1", "task_1").model_dump()
        for _ in range(3):
            a = _send(ws_a, "step", step)
        assert a["data"]["observation"]["day"] == 3

        # Session B is still on day 0 of its own scenario.
        b_state = _send(ws_b, "state")
        assert b_state["data"]["step_count"] == 0
        b = _send(ws_b, "step", {"assignments": [], "contingency_action": "none"})
        assert b["data"]["observation"]["day"] == 1
        assert len(b["data"]["observation"]["tasks"]) == len(hard_start["tasks"])
        assert len(a["data"]["observation"]["tasks"]) != len(hard_start["tasks"])


def test_default_limit_refuses_a_second_session(monkeypatch):
    monkeypatch.delenv(MAX_CONCURRENT_ENVS_VAR, raising=False)
    client = TestClient(build_app())

    with client.websocket_connect("/ws") as ws_a:
        assert _send(ws_a, "reset", {"task_id": "easy"})["type"] == "observation"
        with client.websocket_connect("/ws") as ws_b:
            error = json.loads(ws_b.receive_text())
    assert error["type"] == "error"
    assert error["data"]["code"] == "CAPACITY_REACHED"
    assert error["data"]["max_sessions"] == 1
