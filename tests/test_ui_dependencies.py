"""Dependency graph with the critical path highlighted (plan #122)."""

import plotly.graph_objects as go
import pytest

from apm_env.server.custom_gradio_ui import build_gradio_ui
from apm_env.server.ui_core import (
    GENERATED_PRESETS,
    critical_path,
    default_observation,
    dependency_figure,
    graph_layout,
)
from apm_env.tasks import SHIPPED_SCENARIOS


def _t(task_id, effort, deps=(), status="todo"):
    return {
        "id": task_id,
        "original_effort": effort,
        "remaining_effort": effort,
        "dependencies": list(deps),
        "status": status,
    }


DIAMOND = [_t("a", 2), _t("b", 5, ["a"]), _t("c", 1, ["a"]), _t("d", 3, ["b", "c"])]


def test_critical_path_is_the_longest_chain_by_effort():
    assert critical_path(DIAMOND) == ["a", "b", "d"]


def test_critical_path_ignores_cancelled_tasks_and_unknown_dependencies():
    tasks = [_t("a", 2), _t("b", 9, ["a"], "cancelled"), _t("c", 1, ["a", "ghost"])]
    assert critical_path(tasks) == ["a", "c"]
    assert critical_path([]) == []


def test_layout_puts_a_task_after_everything_it_depends_on():
    pos = graph_layout(DIAMOND)
    assert pos["a"][0] == 0 and pos["b"][0] == pos["c"][0] == 1 and pos["d"][0] == 2
    assert pos["b"][1] != pos["c"][1]


def test_figure_marks_the_critical_path_and_status_in_words():
    tasks = [*DIAMOND[:3], _t("d", 3, ["b", "c"], "blocked")]
    fig = dependency_figure({"tasks": tasks})
    lines = {t.name: t for t in fig.data if t.mode == "lines"}
    assert lines["Critical path (most effort)"].line.width > lines["Dependency"].line.width
    nodes = next(t for t in fig.data if t.name == "Task")
    labels = dict(zip([lbl.split("<br>")[0] for lbl in nodes.text], nodes.text))
    # Not colour alone: the label carries the status word and the CRITICAL flag.
    assert "blocked" in labels["d"] and "CRITICAL" in labels["d"]
    assert "CRITICAL" not in labels["c"]
    assert len(fig.layout.annotations) == 4  # one arrow per dependency edge
    assert fig.to_json()


def test_empty_observation_gives_a_placeholder():
    assert isinstance(dependency_figure(None), go.Figure)
    assert dependency_figure({"tasks": []}).layout.annotations[0].text == "No tasks yet."


@pytest.mark.parametrize("task_id", [*SHIPPED_SCENARIOS, *GENERATED_PRESETS])
def test_every_scenario_draws(task_id):
    obs = default_observation(task_id)
    path = critical_path(obs["tasks"])
    assert path and all(p in {t["id"] for t in obs["tasks"]} for p in path)
    assert dependency_figure(obs).to_json()


def test_ui_fills_the_graph_panel():
    handlers = {f.fn.__name__: f.fn for f in build_gradio_ui().fns.values() if f.fn}
    preview = handlers["preview_scenario"]("medium", 0)
    assert isinstance(preview[12], go.Figure) and preview[12].data
