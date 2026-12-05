"""
Gradio-free building blocks of the Mission Control dashboard (plan #123-#125).

Everything here is plain Python (plotly figures aside) so it can be tested
without a browser: scenario choices, the session manager used when the UI runs
outside OpenEnv's web interface, and the real first observation of a scenario.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import plotly.graph_objects as go
from openenv.core.env_server.serialization import deserialize_action, serialize_observation
from pydantic import ValidationError

from ..graders import compute_final_score
from ..graders.base_grader import (
    QUALITY_WEIGHT,
    _compute_budget_score,
    _compute_completion_score,
    _compute_deadline_score,
    _compute_team_health_score,
)
from ..models import ProjectAction, ProjectObservation, ProjectState
from ..render import render_text
from ..tasks import SHIPPED_SCENARIOS, TASK_REGISTRY, is_seeded
from ..tasks.generator import DIFFICULTIES, generated_task_id
from ..tasks.sim_config import SimConfig
from ..trajectories import SCHEMA_VERSION, read_trajectory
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


# ---------------------------------------------------------------------------
# Replay viewer for JSONL trajectories (plan #121; schema in docs/TRAJECTORIES.md)
# ---------------------------------------------------------------------------

#: Where the replay viewer looks for trajectory files to pick from.
TRAJECTORY_DIR_VAR = "APM_TRAJECTORY_DIR"
DEFAULT_TRAJECTORY_DIR = "outputs"
MAX_LISTED_TRAJECTORIES = 200


class ReplayError(ValueError):
    """A trajectory file the viewer can't show; the message says why."""


def list_trajectory_files(directory: Optional[str] = None) -> List[str]:
    """The ``*.jsonl`` files under ``directory`` (default: $APM_TRAJECTORY_DIR or outputs/)."""
    root = Path(directory or os.environ.get(TRAJECTORY_DIR_VAR) or DEFAULT_TRAJECTORY_DIR)
    if not root.is_dir():
        return []
    return sorted(str(p) for p in root.rglob("*.jsonl"))[:MAX_LISTED_TRAJECTORIES]


def load_replay(path: Any) -> Dict[str, Any]:
    """
    Read a trajectory file into ``{"start", "frames", "end"}`` for the viewer.

    There is one frame per step (its observation is the one the action was
    chosen from), then a last frame for the final observation with no action.
    A file without an ``end`` record (a failed episode) still replays.

    Raises:
        ReplayError: if the file is missing, not JSONL, or not a trajectory.
    """
    try:
        records = read_trajectory(Path(path))
    except OSError as error:
        raise ReplayError(f"Cannot read {path}: {error.strerror or error}") from error
    except ValueError as error:
        raise ReplayError(f"Not a JSONL file: {error}") from error
    if not records or not all(isinstance(r, dict) for r in records):
        raise ReplayError("The file has no trajectory records.")
    start = records[0]
    if start.get("type") != "start":
        raise ReplayError("The first record must be a 'start' record (see docs/TRAJECTORIES.md).")
    if start.get("schema_version") != SCHEMA_VERSION:
        raise ReplayError(
            f"Unsupported schema_version {start.get('schema_version')!r} "
            f"(this viewer reads {SCHEMA_VERSION})."
        )
    steps = [r for r in records[1:] if r.get("type") == "step"]
    ends = [r for r in records[1:] if r.get("type") == "end"]
    end = ends[-1] if ends else None
    frames: List[Dict[str, Any]] = []
    for record in steps:
        frames.append(
            {
                "step": record.get("step"),
                "observation": record.get("observation"),
                "action": record.get("action"),
                "reward": record.get("reward", 0.0),
                "breakdown": record.get("reward_breakdown") or {},
                "done": bool(record.get("done")),
                "info": record.get("info"),
            }
        )
    final_obs = (end or {}).get("observation") or (frames[-1]["observation"] if frames else None)
    if end is not None or not frames:
        frames.append(
            {
                "step": None,
                "observation": final_obs or start.get("observation"),
                "action": None,
                "reward": None,
                "breakdown": {},
                "done": True,
                "info": None,
            }
        )
    for frame in frames:
        try:
            ProjectObservation.model_validate(frame["observation"])
        except ValidationError as error:
            raise ReplayError(f"A step has an invalid observation: {error.errors()[0]}") from error
    return {"start": start, "frames": frames, "end": end}


def replay_summary(replay: Dict[str, Any]) -> str:
    """Markdown header of a loaded trajectory: scenario, policy, steps, return and score."""
    start, end = replay["start"], replay["end"]
    lines = [
        f"**Scenario** {start.get('task_id')} | **policy** {start.get('policy')} | "
        f"**seed** {start.get('seed')} | **scoring version** {start.get('scoring_version')}",
    ]
    if end is None:
        lines.append("No end record: this episode did not finish.")
    else:
        score = end.get("final_score")
        lines.append(
            f"**Steps** {end.get('steps')} | **return** {end.get('episode_return', 0.0):.2f} | "
            f"**final score** {'n/a' if score is None else f'{score:.3f}'}"
        )
    return "\n\n".join(lines)


def replay_frame(replay: Dict[str, Any], index: Any) -> Dict[str, Any]:
    """
    What the viewer shows for frame ``index`` (clamped to the valid range).

    Keys: ``label``, ``text`` (render_text of the observation), ``action`` (a
    JSON-ready dict, or None on the final frame), ``breakdown`` (rows of
    ``[component, value]``, with a total) and ``reward``.
    """
    frames = replay["frames"]
    i = min(len(frames) - 1, max(0, int(index or 0)))
    frame = frames[i]
    obs = ProjectObservation.model_validate(frame["observation"])
    final = frame["step"] is None
    breakdown = [[k, round(float(v), 4)] for k, v in frame["breakdown"].items()]
    if breakdown:
        breakdown.append(
            ["total (raw reward)", round(sum(float(v) for v in frame["breakdown"].values()), 4)]
        )
    return {
        "label": "Final state"
        if final
        else f"Step {frame['step']} of {len(frames) - (1 if replay['end'] else 0)}",
        "text": render_text(obs),
        "action": frame["action"],
        "breakdown": breakdown,
        "reward": frame["reward"],
        "info": frame["info"],
    }


# ---------------------------------------------------------------------------
# Dependency graph with the critical path highlighted (plan #122)
# ---------------------------------------------------------------------------


def _in_scope(tasks: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {str(t["id"]): t for t in tasks if t.get("status") != "cancelled"}


def critical_path(tasks: Sequence[Dict[str, Any]]) -> List[str]:
    """
    The dependency chain with the most estimated effort, in dependency order.

    Effort is each task's ``original_effort``; cancelled tasks and dependencies
    on unknown tasks are ignored. Ties go to the task listed first.
    """
    by_id = _in_scope(tasks)
    best: Dict[str, Tuple[float, List[str]]] = {}

    def chain(task_id: str, visiting: Tuple[str, ...] = ()) -> Tuple[float, List[str]]:
        if task_id in best:
            return best[task_id]
        effort = float(by_id[task_id].get("original_effort") or 0.0)
        top: Tuple[float, List[str]] = (0.0, [])
        for dep in by_id[task_id].get("dependencies", []):
            if dep in by_id and dep not in visiting:  # a cycle can't happen in a valid scenario
                candidate = chain(dep, (*visiting, task_id))
                if candidate[0] > top[0]:
                    top = candidate
        best[task_id] = (top[0] + effort, [*top[1], task_id])
        return best[task_id]

    result: Tuple[float, List[str]] = (0.0, [])
    for task_id in by_id:
        candidate = chain(task_id)
        if candidate[0] > result[0]:
            result = candidate
    return result[1]


def graph_layout(tasks: Sequence[Dict[str, Any]]) -> Dict[str, Tuple[float, float]]:
    """Task id -> (x, y): x is the longest dependency chain before the task, y spreads a column."""
    by_id = _in_scope(tasks)
    depth: Dict[str, int] = {}

    def level(task_id: str, visiting: Tuple[str, ...] = ()) -> int:
        if task_id not in depth:
            deps = [
                d
                for d in by_id[task_id].get("dependencies", [])
                if d in by_id and d not in visiting
            ]
            depth[task_id] = 1 + max((level(d, (*visiting, task_id)) for d in deps), default=-1)
        return depth[task_id]

    columns: Dict[int, List[str]] = {}
    for task_id in by_id:
        columns.setdefault(level(task_id), []).append(task_id)
    layout: Dict[str, Tuple[float, float]] = {}
    for x, ids in columns.items():
        for i, task_id in enumerate(ids):
            layout[task_id] = (float(x), (len(ids) - 1) / 2 - i)
    return layout


# Status -> (marker symbol, short word). The word is in the node's label, so
# status never depends on the marker's colour.
_STATUS_MARKERS = {
    "done": ("square", "done"),
    "in_progress": ("circle", "active"),
    "blocked": ("x", "blocked"),
    "todo": ("circle-open", "todo"),
    "deferred": ("triangle-down", "deferred"),
    "dropped": ("triangle-down", "dropped"),
}


def dependency_figure(obs: Optional[Dict[str, Any]]) -> go.Figure:
    """Dependency graph of an observation's tasks; the critical path is thick and labelled."""
    fig = go.Figure()
    tasks = list((obs or {}).get("tasks", []))
    layout = dict(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        showlegend=True,
        legend=dict(orientation="h", y=-0.05),
    )
    pos = graph_layout(tasks)
    if not pos:
        fig.update_layout(
            **layout, height=260, annotations=[dict(text="No tasks yet.", showarrow=False)]
        )
        return fig
    by_id = _in_scope(tasks)
    path = critical_path(tasks)
    path_edges = set(zip(path, path[1:]))
    edges = [
        (dep, tid) for tid, t in by_id.items() for dep in t.get("dependencies", []) if dep in pos
    ]
    for critical in (False, True):
        group = [e for e in edges if (e in path_edges) == critical]
        if not group:
            continue
        xs: List[Optional[float]] = []
        ys: List[Optional[float]] = []
        for src, dst in group:
            xs += [pos[src][0], pos[dst][0], None]
            ys += [pos[src][1], pos[dst][1], None]
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                name="Critical path (most effort)" if critical else "Dependency",
                line=dict(
                    color="#FFB84D" if critical else "#8B93B0",
                    width=5 if critical else 1.5,
                    dash="solid" if critical else "dot",
                ),
                hoverinfo="skip",
            )
        )
    # Arrow heads, so the direction (dependency -> dependent task) is visible
    fig.update_layout(
        annotations=[
            dict(
                x=pos[dst][0],
                y=pos[dst][1],
                ax=pos[src][0],
                ay=pos[src][1],
                xref="x",
                yref="y",
                axref="x",
                ayref="y",
                showarrow=True,
                arrowhead=2,
                arrowsize=1.2,
                arrowwidth=1,
                arrowcolor="#FFB84D" if (src, dst) in path_edges else "#8B93B0",
                standoff=14,
            )
            for src, dst in edges
        ]
    )
    ids = list(pos)
    symbols, labels, hovers = [], [], []
    for task_id in ids:
        t = by_id[task_id]
        symbol, word = _STATUS_MARKERS.get(t.get("status", "todo"), ("circle-open", "todo"))
        on_path = task_id in path
        symbols.append(symbol)
        labels.append(f"{task_id}<br>{word}{' | CRITICAL' if on_path else ''}")
        hovers.append(
            f"{t.get('name') or task_id} ({t.get('priority', '')})<br>status: {t.get('status')}"
            f"<br>effort left: {t.get('remaining_effort')} of {t.get('original_effort')} days"
            f"<br>needs: {', '.join(t.get('dependencies', [])) or 'nothing'}"
            f"{'<br>on the critical path' if on_path else ''}"
            f"{'<br>flagged critical by the scenario' if t.get('is_critical_path') else ''}"
        )
    fig.add_trace(
        go.Scatter(
            x=[pos[i][0] for i in ids],
            y=[pos[i][1] for i in ids],
            mode="markers+text",
            name="Task",
            text=labels,
            textposition="bottom center",
            hovertext=hovers,
            hoverinfo="text",
            marker=dict(
                symbol=symbols,
                size=22,
                color="#00D9FF",
                line=dict(width=[4 if i in path else 1 for i in ids], color="#FFB84D"),
            ),
        )
    )
    columns = max(x for x, _ in pos.values()) + 1
    rows = max(1, max(abs(y) for _, y in pos.values()) * 2 + 1)
    fig.update_layout(**layout, height=int(max(300, 90 * rows + 80)), width=None)
    fig.update_xaxes(range=[-0.6, columns - 0.4])
    fig.update_yaxes(range=[-rows / 2 - 0.5, rows / 2 + 0.5])
    return fig


# ---------------------------------------------------------------------------
# Manual play: options a scenario enables, action building, end-of-game score (plan #124)
# ---------------------------------------------------------------------------

#: Scenario options that unlock extra action fields, with the control each one shows.
ACTION_OPTIONS = {
    "risk_mitigation": "mitigate_risks",
    "contractor_release": "release_contractor",
    "scope_negotiation": "cut_scope",
}


def scenario_options(task_id: str, seed: Any = None) -> Dict[str, bool]:
    """Which optional mechanics (``ACTION_OPTIONS``, ``quality_tracking``) a scenario turns on."""
    loader = TASK_REGISTRY[task_id.lower().strip()]
    config = loader(seed=int(seed or 0)) if is_seeded(loader) else loader()
    overrides = SimConfig.overrides(config.get("sim_config"))
    return {
        name: bool(overrides.get(name, False)) for name in (*ACTION_OPTIONS, "quality_tracking")
    }


def cuttable_tasks(obs: Dict[str, Any]) -> List[str]:
    """
    Ids of the tasks a scope cut can take out (the environment's rules).

    Unresolved, not on the critical path, and no unresolved task depends on it.
    """
    tasks = obs.get("tasks", [])
    resolved = {"done", "cancelled", "deferred", "dropped"}
    needed = {
        dep for t in tasks if t.get("status") not in resolved for dep in t.get("dependencies", [])
    }
    return [
        str(t["id"])
        for t in tasks
        if t.get("status") not in resolved
        and not t.get("is_critical_path")
        and t["id"] not in needed
    ]


def build_action_data(
    assignments: Sequence[Dict[str, str]],
    contingency: Optional[str] = None,
    reprioritized: Optional[Sequence[str]] = None,
    rest: Optional[Sequence[str]] = None,
    mitigate_risks: Optional[Sequence[str]] = None,
    release_contractor: bool = False,
    cut_scope: Optional[Sequence[str]] = None,
    options: Optional[Dict[str, bool]] = None,
) -> Dict[str, Any]:
    """
    The ProjectAction payload for one manual day.

    The option-gated fields (mitigation, release, scope cuts) are only sent
    when ``options`` says the scenario enables them, so a stale control can't
    submit a request the environment would refuse.
    """
    options = options or {}
    data: Dict[str, Any] = {
        "assignments": list(assignments),
        "reprioritized_tasks": list(reprioritized or []),
        "contingency_action": contingency or "none",
        "rest": list(rest or []),
    }
    if options.get("risk_mitigation"):
        data["mitigate_risks"] = list(mitigate_risks or [])
    if options.get("contractor_release"):
        data["release_contractor"] = bool(release_contractor)
    if options.get("scope_negotiation"):
        data["cut_scope"] = list(cut_scope or [])
    return data


# The base grader's weights (graders/base_grader.py); tests check that these
# reproduce compute_final_score, so a change there can't go unnoticed here.
SCORE_WEIGHTS = (
    ("Completion", 0.35),
    ("Deadline", 0.25),
    ("Budget", 0.15),
    ("Team health", 0.15),
    ("Stakeholder satisfaction", 0.10),
)


def score_breakdown(
    state: ProjectState, obs: Dict[str, Any], episode_return: Optional[float] = None
) -> Dict[str, Any]:
    """
    The end-of-game score split into the grader's parts.

    ``rows`` are (name, weight, score, points) of the base grader; with quality
    tracking ``quality`` is the quality score and ``base_score`` the score
    after it is mixed in. ``adjustment`` is whatever the scenario's own grader
    added on top of that, so ``final_score`` always adds up. ``settlement`` and
    ``terminal_reward`` come from the final observation.
    """
    scores = (
        _compute_completion_score(state),
        _compute_deadline_score(state),
        _compute_budget_score(state),
        _compute_team_health_score(state),
        state.stakeholder_satisfaction,
    )
    rows = [(name, w, sc, w * sc) for (name, w), sc in zip(SCORE_WEIGHTS, scores)]
    base = sum(r[3] for r in rows)
    if state.quality_score is not None:
        base = (1 - QUALITY_WEIGHT) * base + QUALITY_WEIGHT * state.quality_score
    base = max(0.0, min(1.0, base))
    final = obs.get("final_score")
    if final is None:
        final = compute_final_score(state)
    return {
        "rows": rows,
        "quality": state.quality_score,
        "escaped_bugs": list(state.escaped_bugs),
        "base_score": base,
        "adjustment": final - base,
        "final_score": final,
        "settlement": obs.get("settlement"),
        "terminal_reward": (obs.get("reward_breakdown") or {}).get("terminal_score"),
        "episode_return": episode_return,
        "scoring_version": obs.get("scoring_version"),
    }


def score_html(breakdown: Optional[Dict[str, Any]]) -> str:
    """The end-of-game score as an HTML table (words and numbers, no colour-only cues)."""
    if not breakdown:
        return (
            '<div class="event-log" role="status">The score breakdown appears when the '
            "episode ends.</div>"
        )
    b = breakdown
    lines = [
        '<div class="score-card" role="status">',
        f'<div class="panel-title">EPISODE COMPLETE: FINAL SCORE {b["final_score"]:.3f}</div>',
        '<div class="score-wrap"><table class="score-table"><caption>Grader components</caption>'
        '<thead><tr><th scope="col">Component</th><th scope="col">Weight</th>'
        '<th scope="col">Score</th><th scope="col">Points</th></tr></thead><tbody>',
    ]
    for name, weight, score, points in b["rows"]:
        lines.append(
            f"<tr><th scope='row'>{name}</th><td>{weight:.0%}</td>"
            f"<td>{score:.3f}</td><td>{points:.3f}</td></tr>"
        )
    if b["quality"] is not None:
        lines.append(
            f"<tr><th scope='row'>Quality (mixed in at {QUALITY_WEIGHT:.0%})</th>"
            f"<td>{QUALITY_WEIGHT:.0%}</td><td>{b['quality']:.3f}</td><td></td></tr>"
        )
    lines.append(
        f"<tr><th scope='row'>Score before scenario rules</th><td></td><td></td><td>{b['base_score']:.3f}</td></tr>"
    )
    lines.append(
        f"<tr><th scope='row'>Scenario grader adjustment</th><td></td><td></td>"
        f"<td>{b['adjustment']:+.3f}</td></tr>"
    )
    lines.append(
        f"<tr><th scope='row'>Final score</th><td></td><td></td><td>{b['final_score']:.3f}</td></tr>"
    )
    lines.append("</tbody></table></div>")
    if b["quality"] is not None:
        bugs = ", ".join(b["escaped_bugs"]) or "none"
        lines.append(f"<p>Quality: escaped bugs in {bugs}.</p>")
    settlement = b["settlement"]
    if settlement:
        lines.append(
            f"<p>Settlement: the episode ended early ({settlement.get('reason')}); "
            f"{settlement.get('days')} remaining days were settled with no progress "
            f"(cost {settlement.get('cost')}, stakeholder satisfaction "
            f"{settlement.get('satisfaction_before')} to {settlement.get('satisfaction_after')}).</p>"
        )
    else:
        lines.append("<p>Settlement: none (the episode was not ended early by a failure).</p>")
    terminal = b["terminal_reward"]
    if terminal is not None:
        lines.append(f"<p>Terminal reward (raw): {terminal:.2f}.</p>")
    if b["episode_return"] is not None:
        lines.append(f"<p>Episode return (sum of step rewards): {b['episode_return']:.2f}.</p>")
    lines.append("</div>")
    return "".join(lines)


# ---------------------------------------------------------------------------
# Accessible HTML pieces (plan #125)
# ---------------------------------------------------------------------------


def metric_card(
    label: str, value: str, color: Optional[str] = None, size: Optional[int] = None
) -> str:
    """
    A labelled metric: a named group whose label and value read together.

    ``color`` is one of the palette names (amber, cyan, green, red) and only
    decorates the value; the label and the value carry the meaning.
    """
    style = ""
    if color:
        style += f"color: var(--{color});"
    if size:
        style += f" font-size: {size}px;"
    style_attr = f' style="{style.strip()}"' if style else ""
    return (
        f'<div class="metric-card" role="group" aria-label="{label}: {value}">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value"{style_attr}>{value}</div></div>'
    )


def burnout_level(value: float) -> str:
    """The burnout meter's level as a word, so it doesn't rest on the bar's colour."""
    percent = int(value * 100)
    if percent > 70:
        return "HIGH"
    if percent > 40:
        return "ELEVATED"
    return "LOW"
