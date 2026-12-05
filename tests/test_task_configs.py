"""Tests for the scenario (task) configuration generators."""

from apm_env.tasks import get_easy_task, get_hard_task, get_medium_task


def test_easy_task_config():
    config = get_easy_task()
    assert config["task_id"] == "easy"
    assert config["seed"] == 42
    assert config["total_days"] == 12
    assert len(config["employees"]) == 3
    assert len(config["tasks"]) == 5
    assert len(config["scheduled_events"]) == 0  # No events for easy


def test_medium_task_config():
    config = get_medium_task()
    assert config["task_id"] == "medium"
    assert config["seed"] == 1337
    assert config["total_days"] == 18
    assert len(config["employees"]) == 4
    assert len(config["tasks"]) == 9
    assert len(config["scheduled_events"]) == 2


def test_hard_task_config():
    config = get_hard_task()
    assert config["task_id"] == "hard"
    assert config["seed"] == 9001
    assert config["total_days"] == 22
    assert len(config["employees"]) == 5
    assert len(config["tasks"]) == 15
    assert len(config["scheduled_events"]) == 6
