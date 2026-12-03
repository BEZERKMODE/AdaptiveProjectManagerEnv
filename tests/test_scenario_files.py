"""Tests for the YAML scenario files and their loader (tasks/loader.py)."""

import fnmatch
import hashlib
import json
from pathlib import Path

import pytest
import yaml
from pydantic import BaseModel

from apm_env.models import EmployeeState, RiskState, TaskState
from apm_env.tasks import SHIPPED_SCENARIOS, TASK_REGISTRY, is_seeded
from apm_env.tasks.loader import (
    SCENARIO_DIR,
    build_scenario,
    load_scenario,
    load_scenario_file,
    scenario_path,
)

SHIPPED = SHIPPED_SCENARIOS

# sha256 of each loaded scenario in canonical form (see _canonical). Recorded
# when the scenarios moved from Python modules (tasks/easy.py, ...) to YAML
# (plan #56), from the old modules' output, which the YAML reproduced exactly.
# A scenario edit changes these on purpose: update them together with the
# golden trajectories (scripts/regen_golden.py). medium, hard and the
# medium/hard-tier later scenarios were re-recorded when they gained
# "sim_config: {technical_debt: true}" (technical debt became a scenario
# setting instead of a check on the task id); the golden trajectories prove
# medium and hard still play exactly as before.
FINGERPRINTS = {
    "easy": "8eaad4f2232000655d2554f0821b0b84cb8280695345faf2e7dc10b44be8cb7a",
    "medium": "08a48b100e14c135c5651423051cbebeb7035157a0098aa08e326b5b2c5ac716",
    "hard": "80cb8e50bbdf3655bc37673f4a6e95df6d85e8514226c59c2bcf9758107d470e",
    # Scenarios added later (plan #108-#111), recorded when they were added
    "mobile_app_launch": "3ec930e94fc40fce3fb8f2cac94d7a8595f3fa58d32175f163b161599b5915dc",
    "data_platform_migration": "0dbb38df4f5f386625f5df273f8f982ce416191caab2ca61d1f597f017c09393",
    "security_incident_response": "4ae64c2ed8314ac73d91e2b16d60d1faf8162750186c1eb0b9f44b1d9eb81e8d",
    "open_source_release": "9f3ac9b48238643aff64d7d82612550418bc9f541e821de70e05d303e8688c8e",
}


# Optional model fields added after the fingerprints were recorded, with their
# defaults. _canonical leaves them out while they hold the default, so the
# recorded fingerprints still prove that the shipped content is unchanged.
# Model dumps (add_task event tasks) are filtered the same way.
LATER_FIELDS = {"skill_levels": {}, "quality": None}


def _later_default(key, value):
    return key in LATER_FIELDS and value == LATER_FIELDS[key]


def _canonical(value):
    """JSON-ready form that keeps model types and int/float distinctions."""
    if isinstance(value, BaseModel):
        return {
            "__model__": type(value).__name__,
            **{k: _canonical(v) for k, v in value.__dict__.items() if not _later_default(k, v)},
        }
    if isinstance(value, dict):
        return {k: _canonical(v) for k, v in value.items() if not _later_default(k, v)}
    if isinstance(value, (list, tuple)):
        return [_canonical(v) for v in value]
    return value


def _fingerprint(config):
    text = json.dumps(_canonical(config), sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def _data(name):
    return yaml.safe_load(scenario_path(name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", SHIPPED)
def test_shipped_scenario_content_is_unchanged(name):
    assert _fingerprint(load_scenario(name)) == FINGERPRINTS[name]


def test_every_scenario_file_is_registered():
    files = {p.stem for p in SCENARIO_DIR.glob("*.yaml")}
    assert files == set(SHIPPED)


@pytest.mark.parametrize(
    "alias, name",
    [
        ("easy", "easy"),
        ("small_web_launch", "easy"),
        ("medium", "medium"),
        ("startup_mvp_crunch", "medium"),
        ("hard", "hard"),
        ("enterprise_migration_crisis", "hard"),
        ("mobile_app_launch", "mobile_app_launch"),
        ("mobile", "mobile_app_launch"),
        ("data_platform_migration", "data_platform_migration"),
        ("data_migration", "data_platform_migration"),
        ("security_incident_response", "security_incident_response"),
        ("incident_response", "security_incident_response"),
        ("open_source_release", "open_source_release"),
        ("oss_release", "open_source_release"),
    ],
)
def test_registry_loads_the_scenario_files(alias, name):
    # The file-backed entries; the generated ones (tests/test_generator.py) have no file
    assert {k for k, loader in TASK_REGISTRY.items() if not is_seeded(loader)} == {
        "easy",
        "small_web_launch",
        "medium",
        "startup_mvp_crunch",
        "hard",
        "enterprise_migration_crisis",
        "mobile_app_launch",
        "mobile",
        "data_platform_migration",
        "data_migration",
        "security_incident_response",
        "incident_response",
        "open_source_release",
        "oss_release",
    }
    assert TASK_REGISTRY[alias]() == load_scenario(name)


@pytest.mark.parametrize("name", SHIPPED)
def test_loaded_config_shape(name):
    config = load_scenario(name)
    assert config["task_id"] == name
    assert all(isinstance(e, EmployeeState) for e in config["employees"])
    assert all(isinstance(t, TaskState) for t in config["tasks"])
    assert all(isinstance(r, RiskState) for r in config["risks"])
    for event in config["scheduled_events"]:
        if event["type"] == "add_task":
            # A full TaskState dict, as the environment's add_task handler expects
            assert event["task"] == TaskState(**event["task"]).model_dump()


def test_each_load_returns_a_fresh_config():
    first = load_scenario("hard")
    first["tasks"][0].remaining_effort = 99.0
    first["scheduled_events"][0]["duration"] = 99
    first["scheduled_events"][1]["task"]["dependencies"].append("task_1")

    second = load_scenario("hard")
    assert second["tasks"][0].remaining_effort != 99.0
    assert second["scheduled_events"][0]["duration"] != 99
    assert "task_1" not in second["scheduled_events"][1]["task"]["dependencies"]


def test_risks_and_events_default_to_empty():
    data = _data("easy")
    del data["risks"], data["scheduled_events"]
    config = build_scenario(data)
    assert config["risks"] == [] and config["scheduled_events"] == []


def _problems(data):
    with pytest.raises(ValueError) as exc_info:
        build_scenario(data, source="test.yaml")
    return str(exc_info.value)


def test_missing_and_unknown_top_level_keys():
    data = _data("easy")
    del data["seed"]
    data["deadline"] = 3
    message = _problems(data)
    assert "Invalid scenario file test.yaml" in message
    assert "missing key(s): seed" in message
    assert "unknown key(s): deadline" in message


def test_unknown_field_in_an_employee_is_an_error():
    data = _data("easy")
    data["employees"][0]["skils"] = ["frontend"]
    assert "employees[0] has unknown field(s): skils" in _problems(data)


def test_invalid_field_value_is_reported_with_its_location():
    data = _data("easy")
    data["tasks"][1]["priority"] = "urgent"
    assert "tasks[1].priority: Input should be" in _problems(data)


def test_invalid_event_task_is_reported():
    data = _data("hard")
    event = next(e for e in data["scheduled_events"] if e["type"] == "add_task")
    del event["task"]["required_skill"]
    assert "].task.required_skill: Field required" in _problems(data)


def test_scenario_rules_are_checked():
    data = _data("easy")
    data["tasks"][0]["dependencies"] = ["task_99"]
    assert "depends on unknown task 'task_99'" in _problems(data)


def test_sim_config_is_accepted_and_checked():
    data = _data("easy")
    data["sim_config"] = {"burnout_work_rate": 0.2}
    assert build_scenario(data)["sim_config"] == {"burnout_work_rate": 0.2}

    data["sim_config"] = {"burnout_work_rate": -1}
    assert "sim_config.burnout_work_rate" in _problems(data)


def test_top_level_must_be_a_mapping():
    assert "expected a mapping at the top level" in _problems(["not", "a", "scenario"])


def test_load_scenario_file(tmp_path: Path):
    path = tmp_path / "custom.yaml"
    data = _data("easy")
    data["task_id"] = "custom"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    assert load_scenario_file(path)["task_id"] == "custom"

    bad = tmp_path / "bad.yaml"
    bad.write_text("tasks: [unclosed", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid scenario file"):
        load_scenario_file(bad)


def _runtime_files(root):
    """Files the Docker image and the HF Space can't run without."""
    return [
        *SCENARIO_DIR.glob("*.yaml"),
        *(root / "apm_env" / "server" / "static").glob("*.html"),
        root / "README.md",  # served through ENV_README_PATH; the Space's card
    ]


@pytest.mark.parametrize("ignore_file", [".dockerignore", ".hfignore"])
def test_runtime_files_are_not_ignored_for_deployment(ignore_file):
    """The Docker image and the HF Space need the scenarios, the static page and README."""
    root = Path(__file__).resolve().parent.parent
    lines = [
        line.strip()
        for line in (root / ignore_file).read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    files = _runtime_files(root)
    assert len(files) > 3
    for path in files:
        rel = path.relative_to(root).as_posix()
        parts = rel.split("/")
        # Conservative: a pattern matching the path, any component, or any
        # leading directory counts as excluding the file; a later !pattern
        # matching it re-includes it (last match wins, as in .dockerignore).
        candidates = {rel, *parts, *("/".join(parts[:i]) for i in range(1, len(parts)))}
        excluded_by = None
        for line in lines:
            negated = line.startswith("!")
            pattern = line.lstrip("!").strip("/")
            if any(fnmatch.fnmatch(c, pattern) for c in candidates):
                excluded_by = None if negated else line
        assert excluded_by is None, (excluded_by, rel)
