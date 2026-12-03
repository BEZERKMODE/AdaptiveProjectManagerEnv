"""Replay viewer for JSONL trajectories (plan #121)."""

import json

import pytest

from apm_env.policies import HeuristicPolicy, run_episode
from apm_env.server.custom_gradio_ui import build_gradio_ui
from apm_env.server.ui_core import (
    ReplayError,
    list_trajectory_files,
    load_replay,
    replay_frame,
    replay_summary,
)
from apm_env.trajectories import TrajectoryWriter


@pytest.fixture(scope="module")
def episode(tmp_path_factory):
    path = tmp_path_factory.mktemp("traj") / "heuristic_easy.jsonl"
    with TrajectoryWriter(path) as writer:
        outcome = run_episode(HeuristicPolicy(), "easy", trajectory=writer)
    return path, outcome


def test_replay_has_a_frame_per_step_and_a_final_frame(episode):
    path, outcome = episode
    replay = load_replay(path)
    assert len(replay["frames"]) == outcome.steps + 1
    assert replay["frames"][0]["step"] == 1
    assert replay["frames"][-1]["step"] is None and replay["frames"][-1]["action"] is None
    summary = replay_summary(replay)
    assert "easy" in summary and f"{outcome.final_score:.3f}" in summary


def test_frames_show_observation_action_and_breakdown(episode):
    path, outcome = episode
    replay = load_replay(path)
    first = replay_frame(replay, 0)
    assert first["label"] == f"Step 1 of {outcome.steps}"
    assert first["text"].startswith("Day 0/")
    assert set(first["action"]) >= {"assignments", "contingency_action"}
    assert first["breakdown"][-1][0] == "total (raw reward)"
    last = replay_frame(replay, 10**6)  # clamped to the final frame
    assert last["label"] == "Final state" and last["action"] is None and last["breakdown"] == []
    assert last["text"].startswith(f"Day {outcome.steps}/")
    # The last step's breakdown carries the terminal reward.
    final_step = replay_frame(replay, outcome.steps - 1)
    assert dict(final_step["breakdown"])["terminal_score"] > 0


def test_episode_without_an_end_record_still_replays(episode, tmp_path):
    path, _ = episode
    lines = path.read_text(encoding="utf-8").splitlines()[:-1]
    cut = tmp_path / "cut.jsonl"
    cut.write_text("\n".join(lines) + "\n", encoding="utf-8")
    replay = load_replay(cut)
    assert replay["end"] is None
    assert replay["frames"][-1]["step"] == len(lines) - 1
    assert "did not finish" in replay_summary(replay)


@pytest.mark.parametrize(
    "content, message",
    [
        ("", "no trajectory records"),
        ("not json\n", "Not a JSONL file"),
        ('{"type": "step"}\n', "'start' record"),
        ('{"type": "start", "schema_version": 99}\n', "schema_version"),
        (
            json.dumps({"type": "start", "schema_version": 1, "observation": {"tasks": 3}}) + "\n",
            "invalid observation",
        ),
    ],
)
def test_bad_files_raise_a_clear_error(tmp_path, content, message):
    bad = tmp_path / "bad.jsonl"
    bad.write_text(content, encoding="utf-8")
    with pytest.raises(ReplayError, match=message):
        load_replay(bad)


def test_missing_file_is_an_error(tmp_path):
    with pytest.raises(ReplayError, match="Cannot read"):
        load_replay(tmp_path / "nope.jsonl")


def test_server_files_are_listed_from_the_configured_directory(episode, tmp_path, monkeypatch):
    path, _ = episode
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.jsonl").write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "notes.txt").write_text("x", encoding="utf-8")
    monkeypatch.setenv("APM_TRAJECTORY_DIR", str(tmp_path))
    assert list_trajectory_files() == [str(tmp_path / "sub" / "a.jsonl")]
    assert list_trajectory_files(str(tmp_path / "missing")) == []


def test_ui_handlers_load_and_step_through_a_file(episode):
    path, outcome = episode
    handlers = {f.fn.__name__: f.fn for f in build_gradio_ui().fns.values() if f.fn}
    replay, slider, summary = handlers["load_replay_file"](str(path), None)
    assert slider["maximum"] == outcome.steps and "easy" in summary
    label, text, action, table = handlers["show_replay_frame"](replay, 1)
    assert label.startswith("**Step 2") and text.startswith("Day 1/")
    assert list(table.columns) == ["Component", "Value"]
    _, slider, message = handlers["load_replay_file"](None, None)
    assert slider["interactive"] is False and message == "No file chosen."
    _, _, error = handlers["load_replay_file"](str(path) + ".missing", None)
    assert error.startswith("**Error:**")
    assert handlers["show_replay_frame"](None, 0)[0] == ""
