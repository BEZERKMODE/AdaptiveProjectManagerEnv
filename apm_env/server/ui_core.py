"""
Gradio-free building blocks of the Mission Control dashboard (plan #123-#125).

Everything here is plain Python (plotly figures aside) so it can be tested
without a browser: scenario choices, the session manager used when the UI runs
outside OpenEnv's web interface, and the real first observation of a scenario.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from openenv.core.env_server.serialization import deserialize_action, serialize_observation

from ..models import ProjectAction
from ..tasks import SHIPPED_SCENARIOS
from ..tasks.generator import DIFFICULTIES, generated_task_id
from .environment import AdaptiveProjectManagerEnv

#: Generated presets (tasks/generator.py), easiest first: generated_easy, ...
GENERATED_PRESETS: Tuple[str, ...] = tuple(generated_task_id(d) for d in DIFFICULTIES)

DEFAULT_SCENARIO = "easy"


def scenario_choices() -> List[Tuple[str, str]]:
    """(label, task_id) for every shipped scenario, then the generated presets."""
    choices = [(task_id, task_id) for task_id in SHIPPED_SCENARIOS]
    choices += [(f"{task_id} (generated, needs a seed)", task_id) for task_id in GENERATED_PRESETS]
    return choices


def is_generated(task_id: Optional[str]) -> bool:
    """Whether ``task_id`` is a generated preset, whose reset() takes a seed."""
    return task_id in GENERATED_PRESETS


def reset_kwargs(task_id: str, seed: Any = None) -> Dict[str, Any]:
    """reset() arguments for the UI: the seed only goes to generated presets."""
    kwargs: Dict[str, Any] = {"task_id": task_id}
    if is_generated(task_id) and seed is not None and str(seed) != "":
        kwargs["seed"] = int(seed)
    return kwargs


class LocalManager:
    """
    Stand-in for OpenEnv's WebInterfaceManager when the UI is built without it.

    It owns one environment and offers the two coroutines the UI calls, with
    the same serialized payloads, so the dashboard works standalone and in tests.
    """

    def __init__(self) -> None:
        self.env = AdaptiveProjectManagerEnv()

    async def reset_environment(self, kwargs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return serialize_observation(self.env.reset(**(kwargs or {})))

    async def step_environment(self, action_data: Dict[str, Any]) -> Dict[str, Any]:
        action = deserialize_action(action_data, ProjectAction)
        return serialize_observation(self.env.step(action))  # type: ignore[arg-type]


def default_observation(task_id: str = DEFAULT_SCENARIO, seed: Any = None) -> Dict[str, Any]:
    """The real first observation of a scenario (a fresh reset), as a dict."""
    env = AdaptiveProjectManagerEnv()
    obs = env.reset(**reset_kwargs(task_id, seed))
    data = obs.model_dump(exclude={"metadata"})
    data["reward"] = 0.0
    data["done"] = False
    return data
