"""Structured logging with request and episode ids (plan #76)."""

import logging

import pytest
from fastapi.testclient import TestClient

from apm_env.models import ProjectAction
from apm_env.server.app import build_app
from apm_env.server.environment import AdaptiveProjectManagerEnv
from apm_env.server.structured_log import (
    LOG_LEVEL_VAR,
    LOGGER_NAME,
    KeyValueFormatter,
    configure_logging,
    log_level_from_env,
)


class _ListHandler(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.records = []

    def emit(self, record):
        self.records.append(record)


@pytest.fixture(scope="module")
def client():
    return TestClient(build_app())


@pytest.fixture
def records():
    """Records from the apm_env loggers, at DEBUG and above."""
    logger = logging.getLogger(LOGGER_NAME)
    handler = _ListHandler()
    old_level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    yield handler.records
    logger.removeHandler(handler)
    logger.setLevel(old_level)


def _events(records, event):
    return [r for r in records if getattr(r, "event", None) == event]


def test_reset_logs_the_episode_id(records):
    env = AdaptiveProjectManagerEnv()
    env.reset(task_id="medium")
    (record,) = _events(records, "reset")
    assert record.levelno == logging.INFO
    assert record.episode_id == env.state.episode_id
    assert record.task_id == "medium"
    assert record.request_id is None  # not inside a server request


def test_step_logs_scalars_at_info_and_the_action_at_debug(records):
    env = AdaptiveProjectManagerEnv()
    env.reset(task_id="easy")
    obs = env.step(ProjectAction())
    (step,) = _events(records, "step")
    assert step.levelno == logging.INFO
    assert (step.episode_id, step.step, step.day) == (env.state.episode_id, 1, 1)
    assert step.reward == obs.reward and step.done is False
    # No observation in the INFO line
    line = KeyValueFormatter().format(step)
    assert "tasks" not in line and "employees" not in line and len(line) < 400
    (action,) = _events(records, "action")
    assert action.levelno == logging.DEBUG
    assert action.action == ProjectAction().model_dump_json()


def test_http_reset_logs_the_request_id_and_echoes_it(client, records):
    response = client.post("/reset", json={"task_id": "easy"}, headers={"X-Request-ID": "req-42"})
    assert response.status_code == 200
    assert response.headers["x-request-id"] == "req-42"
    (record,) = _events(records, "reset")
    assert record.request_id == "req-42"
    assert record.episode_id


@pytest.mark.parametrize("header", ["has spaces", "x" * 200, "semi;colon"])
def test_unusable_request_ids_are_replaced(client, records, header):
    response = client.post("/reset", json={"task_id": "easy"}, headers={"X-Request-ID": header})
    generated = response.headers["x-request-id"]
    assert generated != header and len(generated) == 32
    assert _events(records, "reset")[0].request_id == generated


def test_every_http_request_gets_its_own_request_id(client):
    first = client.get("/health").headers["x-request-id"]
    second = client.get("/health").headers["x-request-id"]
    assert first != second


def test_websocket_reset_and_step_share_the_connection_request_id(client, records):
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "reset", "data": {"task_id": "hard"}})
        ws.receive_json()
        ws.send_json({"type": "step", "data": {}})
        ws.receive_json()
    (reset,) = _events(records, "reset")
    (step,) = _events(records, "step")
    assert reset.request_id and reset.request_id == step.request_id
    assert reset.episode_id == step.episode_id


def test_formatter_writes_key_value_pairs():
    record = logging.LogRecord("apm_env.x", logging.INFO, __file__, 1, "reset", None, None)
    record.event = "reset"
    record.request_id = None
    record.episode_id = "ep-1"
    record.note = 'two words "quoted"'
    line = KeyValueFormatter().format(record)
    assert line.startswith("ts=")
    assert " level=INFO logger=apm_env.x event=reset request_id=- episode_id=ep-1 " in line
    assert line.endswith(r'note="two words \"quoted\""')


def test_plain_messages_are_logged_as_msg():
    record = logging.LogRecord("apm_env.x", logging.WARNING, __file__, 1, "hi %s", ("you",), None)
    line = KeyValueFormatter().format(record)
    assert line.endswith('level=WARNING logger=apm_env.x msg="hi you"')


@pytest.mark.parametrize(
    "environ, level",
    [
        ({}, logging.INFO),
        ({LOG_LEVEL_VAR: ""}, logging.INFO),
        ({LOG_LEVEL_VAR: "debug"}, logging.DEBUG),
        ({LOG_LEVEL_VAR: " WARNING "}, logging.WARNING),
    ],
)
def test_log_level_is_read_from_the_variable(environ, level):
    assert log_level_from_env(environ) == level


def test_invalid_log_level_is_rejected():
    with pytest.raises(ValueError, match=LOG_LEVEL_VAR):
        log_level_from_env({LOG_LEVEL_VAR: "chatty"})


def test_configure_logging_is_idempotent(monkeypatch):
    logger = logging.getLogger(LOGGER_NAME)
    old_level = logger.level
    monkeypatch.setenv(LOG_LEVEL_VAR, "warning")
    try:
        configure_logging()
        configure_logging()
        ours = [h for h in logger.handlers if getattr(h, "_apm_structured", False)]
        assert len(ours) == 1
        assert isinstance(ours[0].formatter, KeyValueFormatter)
        assert logger.level == logging.WARNING
        assert logger.propagate is False
    finally:
        logger.setLevel(old_level)
