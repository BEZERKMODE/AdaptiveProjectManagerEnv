"""
Read-only information endpoints: GET /tasks and GET /version.

/tasks describes each shipped scenario (from its YAML file, through
TASK_REGISTRY) so a client can pick a task_id without reading the source.
A generated scenario (tasks/generator.py) is described by the one reset()
gives without a seed (seed 0), and marked "seeded": its figures change with
reset()'s seed.
/version reports the package version and SCORING_VERSION, the two numbers to
quote next to any published score.
"""

from importlib.metadata import PackageNotFoundError, version
from typing import Any, Callable, Dict, List

from pydantic import BaseModel, Field

from ..graders.version import SCORING_VERSION
from ..names import DISTRIBUTION_NAME, ENV_NAME
from ..tasks import TASK_REGISTRY, is_seeded


class ScenarioSummary(BaseModel):
    """One scenario, as listed by GET /tasks."""

    task_id: str = Field(description="Canonical task_id to pass to reset()")
    aliases: List[str] = Field(description="Other task_id values reset() accepts for it")
    name: str = Field(description="Scenario name")
    team_size: int = Field(description="Employees at the start (a contractor can be hired)")
    task_count: int = Field(description="Tasks in the episode, including those added by events")
    initial_task_count: int = Field(description="Tasks known at reset")
    total_days: int = Field(description="Working days before the deadline")
    events: int = Field(description="Scheduled events")
    budget: float = Field(description="Starting budget")
    seeded: bool = Field(
        default=False,
        description="Generated from reset()'s seed (figures shown for seed 0); "
        "fixed scenarios ignore the seed",
    )


class TasksResponse(BaseModel):
    """Response of GET /tasks."""

    tasks: List[ScenarioSummary]


class VersionResponse(BaseModel):
    """Response of GET /version."""

    name: str = Field(description="Distribution name")
    env_name: str = Field(description="OpenEnv environment name")
    version: str = Field(description='Installed package version ("unknown" if not installed)')
    scoring_version: str = Field(description="Version of the step reward and grader rules")


def package_version() -> str:
    """The installed distribution's version, or "unknown" when run uninstalled."""
    try:
        return version(DISTRIBUTION_NAME)
    except PackageNotFoundError:
        return "unknown"


def scenario_summaries() -> List[ScenarioSummary]:
    """Summarize every scenario in TASK_REGISTRY, once each, aliases grouped."""
    names: Dict[Callable[[], Dict[str, Any]], List[str]] = {}
    for task_id, loader in TASK_REGISTRY.items():
        names.setdefault(loader, []).append(task_id)

    summaries = []
    for loader, registered in names.items():
        config = loader()
        task_id = config["task_id"]
        events = config.get("scheduled_events", [])
        added_tasks = sum(1 for event in events if event.get("type") == "add_task")
        summaries.append(
            ScenarioSummary(
                task_id=task_id,
                aliases=[name for name in registered if name != task_id],
                name=config["name"],
                team_size=len(config["employees"]),
                task_count=len(config["tasks"]) + added_tasks,
                initial_task_count=len(config["tasks"]),
                total_days=config["total_days"],
                events=len(events),
                budget=config["budget_total"],
                seeded=is_seeded(loader),
            )
        )
    return summaries


async def tasks() -> TasksResponse:
    """List the scenarios: task_id and aliases, team size, tasks, days, events, budget."""
    return TasksResponse(tasks=scenario_summaries())


async def version_info() -> VersionResponse:
    """Report the package version and the scoring version."""
    return VersionResponse(
        name=DISTRIBUTION_NAME,
        env_name=ENV_NAME,
        version=package_version(),
        scoring_version=SCORING_VERSION,
    )
