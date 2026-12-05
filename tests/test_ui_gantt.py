"""Gantt chart of task progress over the session history (plan #120)."""

import asyncio

import plotly.graph_objects as go

from apm_env.models import ProjectObservation
from apm_env.policies import HeuristicPolicy
from apm_env.server.custom_gradio_ui import build_gradio_ui
from apm_env.server.ui_core import (
    GANTT_STATES,
    LocalManager,
    gantt_figure,
    gantt_segments,
    snapshot,
    task_progress,
)


def _task(task_id, status="todo", remaining=4.0, original=4.0, deadline=None):
    return {
        "id": task_id,
        "status": status,
        "remaining_effort": remaining,
        "original_effort": original,
        "deadline_day": deadline,
    }


def _entry(day, *tasks):
    return {"snapshot": snapshot({"day": day, "tasks": list(tasks)})}


def test_task_progress():
    assert task_progress(_task("a")) == 0.0
    assert task_progress(_task("a", remaining=1.0)) == 0.75
    assert task_progress(_task("a", status="done", remaining=0.0)) == 1.0
    assert task_progress(_task("a", remaining=9.0)) == 0.0  # scope growth is clamped


def test_segments_classify_each_day():
    history = [
        _entry(0, _task("a"), _task("b", "blocked"), _task("c")),
        _entry(1, _task("a", "in_progress", 2.0), _task("b", "blocked"), _task("c")),
        _entry(2, _task("a", "done", 0.0), _task("b", "todo"), _task("c")),
    ]
    states = {(s["task"], s["day"]): s["state"] for s in gantt_segments(history)}
    assert states == {
        ("a", 1): "worked",
        ("b", 1): "blocked",
        ("c", 1): "idle",
        ("a", 2): "completed",
        ("b", 2): "idle",
        ("c", 2): "idle",
    }


def test_finished_tasks_have_no_later_segments():
    history = [
        _entry(0, _task("a", "done", 0.0)),
        _entry(1, _task("a", "done", 0.0)),
    ]
    assert gantt_segments(history) == []


def test_empty_history_gives_a_placeholder_figure():
    fig = gantt_figure([])
    assert isinstance(fig, go.Figure) and not fig.data
    assert "run a day cycle" in fig.layout.annotations[0].text


def test_figure_has_a_trace_per_state_with_patterns_and_deadlines():
    history = [
        _entry(0, _task("a", deadline=3), _task("b", "blocked")),
        _entry(1, _task("a", "in_progress", 2.0, deadline=3), _task("b", "blocked")),
        _entry(2, _task("a", "done", 0.0, deadline=3), _task("b", "todo")),
    ]
    fig = gantt_figure(history, total_days=5)
    bars = {t.name: t for t in fig.data if isinstance(t, go.Bar)}
    assert set(bars) == {"Progress", "Completed", "Waiting on dependencies", "No work"}
    # Not colour alone: every non-plain state has a fill pattern and a text label.
    for label, _color, pattern, tag in GANTT_STATES.values():
        if tag:
            assert bars[label].marker.pattern.shape == pattern != ""
            assert set(bars[label].text) == {tag}
    assert any(t.name == "Deadline" for t in fig.data)
    assert list(fig.layout.xaxis.range) == [0, 5.5]
    assert fig.to_json()  # serializable, as Gradio sends it to the browser


def test_session_through_the_ui_handlers_fills_the_chart():
    demo = build_gradio_ui(LocalManager())
    handlers = {f.fn.__name__: f.fn for f in demo.fns.values() if f.fn is not None}
    obs, history = asyncio.run(handlers["reset_env"]("easy", 0, []))
    policy = HeuristicPolicy()
    policy.reset()
    for _ in range(4):
        action = policy.act(
            ProjectObservation.model_validate(
                {k: v for k, v in obs.items() if not k.startswith("ui_")}
            )
        )
        rows = [[a.employee_id, "", a.task_id] for a in action.assignments]
        obs, history = asyncio.run(
            handlers["execute_day_cycle"](rows, "none", [], "easy", 0, obs, history)
        )
    assert [h["snapshot"]["day"] for h in history] == [0, 1, 2, 3, 4]
    states = {s["state"] for s in gantt_segments(history)}
    assert "worked" in states
    panels = handlers["update_ui_components"](obs, history)
    assert isinstance(panels[11], go.Figure) and panels[11].data
