"""
Gradio-free building blocks of the Mission Control dashboard (plan #123-#125).

Everything here is plain Python (plotly figures aside) so it can be tested
without a browser: scenario choices, the session manager used when the UI runs
outside OpenEnv's web interface, and the real first observation of a scenario.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import plotly.graph_objects as go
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


# ---------------------------------------------------------------------------
# Session history: per-day task snapshots (observations carry no history)
# ---------------------------------------------------------------------------


def task_progress(task: Dict[str, Any]) -> float:
    """Share of a task's effort done (0-1), from an observation's task dict."""
    if task.get("status") == "done":
        return 1.0
    original = float(task.get("original_effort") or 0.0)
    if original <= 0:
        return 0.0
    remaining = float(task.get("remaining_effort") or 0.0)
    return min(1.0, max(0.0, 1.0 - remaining / original))


def snapshot(obs: Dict[str, Any]) -> Dict[str, Any]:
    """The per-task state of one day, kept in the UI session history for the Gantt chart."""
    return {
        "day": int(obs.get("day", 0) or 0),
        "tasks": {
            str(t["id"]): {
                "progress": task_progress(t),
                "status": t.get("status", "todo"),
                "deadline": t.get("deadline_day"),
                "critical": bool(t.get("is_critical_path")),
            }
            for t in obs.get("tasks", [])
        },
    }


# ---------------------------------------------------------------------------
# Gantt chart (plan #120)
# ---------------------------------------------------------------------------

# What a task did during one day. Each state has its own fill pattern and a
# text label, so the chart reads without colour.
GANTT_STATES = {
    "completed": ("Completed", "#00FF88", "x", "DONE"),
    "worked": ("Progress", "#00D9FF", "", ""),
    "blocked": ("Waiting on dependencies", "#FF4757", "/", "WAIT"),
    "idle": ("No work", "#8B93B0", ".", ""),
}


def _day_state(before: Dict[str, Any], after: Dict[str, Any]) -> str:
    if after["status"] == "done" and before["status"] != "done":
        return "completed"
    if after["progress"] > before["progress"] + 1e-9:
        return "worked"
    if after["status"] == "blocked":
        return "blocked"
    return "idle"


def gantt_segments(history: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    One segment per task and day, from consecutive snapshots in the history.

    Each is ``{"task", "day", "state", "progress"}``; day n covers the span
    from n-1 to n. Tasks already finished (or out of scope) before a day have
    no segment on it.
    """
    snaps = [h["snapshot"] for h in history if h.get("snapshot")]
    segments: List[Dict[str, Any]] = []
    for before, after in zip(snaps, snaps[1:]):
        for task_id, now in after["tasks"].items():
            was = before["tasks"].get(task_id)
            if was is None or was["status"] in ("done", "cancelled", "deferred", "dropped"):
                continue
            segments.append(
                {
                    "task": task_id,
                    "day": after["day"],
                    "state": _day_state(was, now),
                    "progress": now["progress"],
                }
            )
    return segments


def gantt_figure(history: Sequence[Dict[str, Any]], total_days: Optional[int] = None) -> go.Figure:
    """Gantt chart of task progress over the days played so far (see gantt_segments)."""
    fig = go.Figure()
    snaps = [h["snapshot"] for h in history if h.get("snapshot")]
    layout = dict(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=30, b=40),
        barmode="overlay",
        legend=dict(orientation="h", y=-0.2),
        xaxis=dict(title="Day", dtick=1, gridcolor="#2A3447"),
    )
    if len(snaps) < 2:
        fig.update_layout(
            **layout,
            height=260,
            annotations=[
                dict(
                    text="Reset a scenario and run a day cycle to see task progress here.",
                    showarrow=False,
                    xref="paper",
                    yref="paper",
                    x=0.5,
                    y=0.5,
                )
            ],
        )
        return fig

    task_ids = list(snaps[-1]["tasks"])
    segments = gantt_segments(history)
    for state, (label, color, pattern, tag) in GANTT_STATES.items():
        rows = [s for s in segments if s["state"] == state]
        if not rows:
            continue
        fig.add_trace(
            go.Bar(
                name=label,
                orientation="h",
                y=[s["task"] for s in rows],
                x=[1] * len(rows),
                base=[s["day"] - 1 for s in rows],
                marker=dict(
                    color=color, pattern=dict(shape=pattern, fgcolor="#0A0E1A"), line=dict(width=1)
                ),
                text=[tag or f"{s['progress']:.0%}" for s in rows],
                textposition="inside",
                customdata=[(s["day"], f"{s['progress']:.0%}") for s in rows],
                hovertemplate=f"%{{y}}, day %{{customdata[0]}}: {label} "
                "(%{customdata[1]} done)<extra></extra>",
            )
        )
    deadlines = [(tid, v["deadline"]) for tid, v in snaps[-1]["tasks"].items() if v["deadline"]]
    if deadlines:
        fig.add_trace(
            go.Scatter(
                name="Deadline",
                mode="markers",
                y=[t for t, _ in deadlines],
                x=[d for _, d in deadlines],
                marker=dict(symbol="diamond", size=11, color="#FFB84D", line=dict(width=1)),
                hovertemplate="%{y}: deadline day %{x}<extra></extra>",
            )
        )
    fig.update_layout(
        **layout,
        height=max(260, 40 * len(task_ids) + 120),
        yaxis=dict(
            categoryorder="array",
            categoryarray=list(reversed(task_ids)),
            title="Task",
            gridcolor="#2A3447",
        ),
    )
    if total_days:
        fig.update_xaxes(range=[0, total_days + 0.5])
    return fig
