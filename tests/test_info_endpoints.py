"""GET /tasks and GET /version (plan #74)."""

import pytest
from fastapi.testclient import TestClient

from apm_env.graders.version import SCORING_VERSION
from apm_env.models import ProjectAction
from apm_env.names import DISTRIBUTION_NAME, ENV_NAME
from apm_env.server import info
from apm_env.server.app import build_app
from apm_env.server.environment import AdaptiveProjectManagerEnv
from apm_env.tasks import SHIPPED_SCENARIOS, TASK_REGISTRY


@pytest.fixture(scope="module")
def client():
    return TestClient(build_app())


def test_tasks_lists_each_scenario_once_with_its_aliases(client):
    response = client.get("/tasks")
    assert response.status_code == 200
    listed = response.json()["tasks"]
    assert [t["task_id"] for t in listed] == [
        *SHIPPED_SCENARIOS,
        "generated_easy",
        "generated_medium",
        "generated_hard",
        "generated_expert",
    ]
    assert {t["task_id"]: t["aliases"] for t in listed} == {
        "easy": ["small_web_launch"],
        "medium": ["startup_mvp_crunch"],
        "hard": ["enterprise_migration_crisis"],
        "mobile_app_launch": ["mobile"],
        "data_platform_migration": ["data_migration"],
        "security_incident_response": ["incident_response"],
        "open_source_release": ["oss_release"],
        "generated_easy": [],
        "generated_medium": ["generated"],
        "generated_hard": [],
        "generated_expert": [],
    }
    assert {t["task_id"]: t["seeded"] for t in listed} == {
        t["task_id"]: t["task_id"].startswith("generated") for t in listed
    }
    every_id = [t["task_id"] for t in listed] + [a for t in listed for a in t["aliases"]]
    assert sorted(every_id) == sorted(TASK_REGISTRY)


def test_tasks_reports_the_scenario_figures(client):
    easy, medium, hard = client.get("/tasks").json()["tasks"][:3]
    assert easy == {
        "task_id": "easy",
        "aliases": ["small_web_launch"],
        "name": "Small Web Launch",
        "team_size": 3,
        "task_count": 5,
        "initial_task_count": 5,
        "total_days": 12,
        "events": 0,
        "budget": 50000.0,
        "seeded": False,
    }
    # The hard scenario adds two tasks through events.
    assert hard["task_count"] == hard["initial_task_count"] + 2
    assert hard["events"] == 6
    assert medium["events"] == 2


@pytest.mark.parametrize("task_id", [*SHIPPED_SCENARIOS, "generated_medium"])
def test_task_count_matches_a_played_episode(task_id):
    """Every task, including event-added ones, is in the final observation."""
    summary = next(s for s in info.scenario_summaries() if s.task_id == task_id)
    env = AdaptiveProjectManagerEnv()
    obs = env.reset(task_id=task_id)
    assert len(obs.employees) == summary.team_size
    assert obs.days_remaining == summary.total_days
    assert obs.budget_remaining == summary.budget
    while not obs.done:
        obs = env.step(ProjectAction())
    assert len(obs.tasks) == summary.task_count


def test_version_reports_package_and_scoring_versions(client):
    response = client.get("/version")
    assert response.status_code == 200
    assert response.json() == {
        "name": DISTRIBUTION_NAME,
        "env_name": ENV_NAME,
        "version": info.package_version(),
        "scoring_version": SCORING_VERSION,
    }
    assert response.json()["version"] != "unknown"  # the test run has the project installed


def test_version_is_unknown_when_not_installed(monkeypatch):
    def missing(name):
        raise info.PackageNotFoundError(name)

    monkeypatch.setattr(info, "version", missing)
    assert info.package_version() == "unknown"
