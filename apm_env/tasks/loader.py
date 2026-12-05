"""
Load scenario definitions from YAML data files.

Each shipped scenario is a file in tasks/scenarios/ (``easy.yaml``, ...). A
file holds the scenario config as plain data; load_scenario turns it into the
config dict the environment uses, with employees, tasks and risks as
EmployeeState / TaskState / RiskState models and add_task event tasks as
TaskState dicts, and checks it with validate_scenario. Every call returns a
fresh config, so callers may change it.

File format (top-level keys):
    task_id, name, seed, total_days, budget_total, daily_burn_rate,
    employees, tasks                 required
    contractor_skills, risks,
    scheduled_events, sim_config,
    stakeholders                     optional (risks and scheduled_events
                                     default to empty lists)
Employees, tasks, risks and stakeholders take the fields of their models; unknown keys
anywhere in them are errors, so a typo can't silently fall back to a default.
A scheduled event may name the risk it belongs to with ``risk_id``
(tasks/risks.py).
"""

import copy
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Type, Union

import yaml
from pydantic import BaseModel, ValidationError

from ..models import EmployeeState, RiskState, StakeholderState, TaskState
from .skills import DEFAULT_CONTRACTOR_SKILLS
from .validation import validate_scenario

SCENARIO_DIR = Path(__file__).resolve().parent / "scenarios"

REQUIRED_KEYS = (
    "task_id",
    "name",
    "seed",
    "total_days",
    "budget_total",
    "daily_burn_rate",
    "employees",
    "tasks",
)
OPTIONAL_KEYS = ("contractor_skills", "risks", "scheduled_events", "sim_config", "stakeholders")

# libyaml's loader is much faster; fall back to the pure-Python one
_Loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def scenario_path(name: str) -> Path:
    """Path of the shipped scenario file for ``name`` (e.g. "easy")."""
    return SCENARIO_DIR / f"{name}.yaml"


@lru_cache(maxsize=None)
def _read(path: Path) -> Any:
    with path.open(encoding="utf-8") as f:
        return yaml.load(f, Loader=_Loader)


def _models(data: Any, model: Type[BaseModel], where: str, errors: List[str]) -> List[BaseModel]:
    """Build one model per entry of ``data`` (a list of mappings)."""
    if not isinstance(data, list):
        errors.append(f"{where} must be a list, not {type(data).__name__}")
        return []
    built = []
    for i, entry in enumerate(data):
        item = _model(entry, model, f"{where}[{i}]", errors)
        if item is not None:
            built.append(item)
    return built


def _model(
    entry: Any, model: Type[BaseModel], where: str, errors: List[str]
) -> Optional[BaseModel]:
    if not isinstance(entry, dict):
        errors.append(f"{where} must be a mapping, not {type(entry).__name__}")
        return None
    unknown = sorted(set(entry) - set(model.model_fields))
    if unknown:
        errors.append(f"{where} has unknown field(s): {', '.join(unknown)}")
        return None
    try:
        return model(**entry)
    except ValidationError as exc:
        for error in exc.errors():
            field = ".".join(str(part) for part in error["loc"])
            errors.append(
                f"{where}.{field}: {error['msg']}" if field else f"{where}: {error['msg']}"
            )
        return None


def build_scenario(data: Any, source: str = "<data>") -> Dict[str, Any]:
    """
    Turn scenario data (as read from a file) into a validated scenario config.

    Raises:
        ValueError: listing every problem found, if the data is invalid.
    """
    if not isinstance(data, dict):
        raise ValueError(f"Invalid scenario file {source}: expected a mapping at the top level")

    errors: List[str] = []
    missing = [key for key in REQUIRED_KEYS if key not in data]
    if missing:
        errors.append(f"missing key(s): {', '.join(missing)}")
    unknown = [key for key in data if key not in REQUIRED_KEYS + OPTIONAL_KEYS]
    if unknown:
        errors.append(f"unknown key(s): {', '.join(unknown)}")

    config: Dict[str, Any] = {}
    for key, value in data.items():
        if key == "employees":
            value = _models(value, EmployeeState, "employees", errors)
        elif key == "tasks":
            value = _models(value, TaskState, "tasks", errors)
        elif key == "risks":
            value = _models(value, RiskState, "risks", errors)
        elif key == "stakeholders":
            value = _models(value, StakeholderState, "stakeholders", errors)
        elif key == "scheduled_events":
            value = _events(value, errors)
        config[key] = value
    config.setdefault("risks", [])
    config.setdefault("scheduled_events", [])

    if errors:
        raise ValueError(f"Invalid scenario file {source}:\n  - " + "\n  - ".join(errors))

    validate_scenario(config, contractor_skills=DEFAULT_CONTRACTOR_SKILLS)
    return config


def _events(data: Any, errors: List[str]) -> List[Dict[str, Any]]:
    """Scheduled events stay dicts; an add_task event's task becomes a full TaskState dict."""
    if not isinstance(data, list):
        errors.append(f"scheduled_events must be a list, not {type(data).__name__}")
        return []
    events = []
    for i, event in enumerate(data):
        if not isinstance(event, dict):
            errors.append(f"scheduled_events[{i}] must be a mapping, not {type(event).__name__}")
            continue
        if event.get("type") == "add_task" and isinstance(event.get("task"), dict):
            task = _model(event["task"], TaskState, f"scheduled_events[{i}].task", errors)
            if task is not None:
                event = {**event, "task": task.model_dump()}
        events.append(event)
    return events


def load_scenario_file(path: Union[str, Path]) -> Dict[str, Any]:
    """
    Load and validate the scenario in a YAML file.

    Raises:
        ValueError: if the file isn't valid YAML or the scenario is invalid.
    """
    path = Path(path).resolve()
    try:
        data = _read(path)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid scenario file {path}: {exc}") from exc
    # _read caches the parsed data; build from a copy so callers can't change it
    return build_scenario(copy.deepcopy(data), source=str(path))


def load_scenario(name: str) -> Dict[str, Any]:
    """Load and validate a shipped scenario by name (tasks/scenarios/<name>.yaml)."""
    return load_scenario_file(scenario_path(name))
