"""The beam-search planner and the solvability claims (plan #113)."""

import json
from pathlib import Path

import pytest

from apm_env.models import ProjectAction
from apm_env.solvers import BeamSettings, all_delivered, replay, solve
from apm_env.tasks import SHIPPED_SCENARIOS, TASK_REGISTRY

REPO_ROOT = Path(__file__).resolve().parent.parent
BEST_KNOWN = REPO_ROOT / "docs" / "best_known_scores.json"

# Scenarios the planner shows completable. hard and data_platform_migration
# are not shown either way: the planner hasn't found a sequence that delivers
# everything, which doesn't prove there is none.
COMPLETABLE = (
    "easy",
    "medium",
    "mobile_app_launch",
    "security_incident_response",
    "open_source_release",
)
NOT_SHOWN = tuple(s for s in SHIPPED_SCENARIOS if s not in COMPLETABLE)

# Timeout-friendly: enough to find a completing plan for each scenario above
CI_SETTINGS = BeamSettings(beam_width=1, random_candidates=0, objective="completion")


def _total_days(task_id):
    return TASK_REGISTRY[task_id]()["total_days"]


@pytest.mark.parametrize("task_id", COMPLETABLE)
def test_the_planner_finds_a_completing_plan(task_id):
    result = solve(task_id, CI_SETTINGS)
    assert result.completable, (task_id, result.least_undelivered)
    final = replay(task_id, result.completing_actions)
    assert all_delivered(final)
    assert final.day <= _total_days(task_id)
    assert final.final_score == pytest.approx(result.completing_score)


def test_the_best_found_plan_replays_to_its_score_and_beats_the_heuristic():
    result = solve("easy", BeamSettings(beam_width=1, random_candidates=1, objective="score"))
    assert result.score >= result.heuristic_score
    assert replay("easy", result.actions).final_score == pytest.approx(result.score)
    assert result.completed == all_delivered(replay("easy", result.actions))


def test_the_search_is_deterministic():
    settings = BeamSettings(beam_width=1, random_candidates=2, objective="score", seed=3)
    first, second = solve("easy", settings), solve("easy", settings)
    assert first.score == second.score
    assert [a.model_dump() for a in first.actions] == [a.model_dump() for a in second.actions]


def test_a_time_limit_returns_the_best_so_far():
    result = solve("easy", BeamSettings(time_limit=0.0))
    assert result.timed_out
    # The heuristic's own episode is played before the search starts
    assert result.score == pytest.approx(result.heuristic_score)


@pytest.mark.parametrize(
    "kwargs", [{"objective": "fastest"}, {"beam_width": 0}, {"random_candidates": -1}]
)
def test_bad_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        BeamSettings(**kwargs)


def test_replay_needs_a_whole_episode():
    with pytest.raises(ValueError, match="ran out"):
        replay("easy", [ProjectAction()])


# The published results (scripts/solve.py, strong settings): the recorded
# action sequences must reproduce every claim when replayed.


def _published():
    data = json.loads(BEST_KNOWN.read_text(encoding="utf-8"))
    return {entry["task_id"]: entry for entry in data["scenarios"]}


def _actions(raw):
    return [ProjectAction(**a) for a in raw]


def test_every_shipped_scenario_has_a_published_result():
    assert list(_published()) == list(SHIPPED_SCENARIOS)


@pytest.mark.parametrize("task_id", SHIPPED_SCENARIOS)
def test_published_best_scores_replay(task_id):
    entry = _published()[task_id]
    final = replay(task_id, _actions(entry["best_actions"]))
    assert final.final_score == pytest.approx(entry["best_score"])
    assert entry["best_score"] >= entry["heuristic_score"]
    assert all_delivered(final) == entry["completed"]


@pytest.mark.parametrize("task_id", SHIPPED_SCENARIOS)
def test_published_completability_replays(task_id):
    entry = _published()[task_id]
    assert entry["completable"] == (task_id in COMPLETABLE)
    if not entry["completable"]:
        assert entry["completing_actions"] is None
        return
    final = replay(task_id, _actions(entry["completing_actions"]))
    assert all_delivered(final)
    assert final.day <= _total_days(task_id)
    assert final.final_score == pytest.approx(entry["completing_score"])


def test_the_readme_quotes_the_published_results():
    import importlib.util

    spec = importlib.util.spec_from_file_location("solve", REPO_ROOT / "scripts" / "solve.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    table = module.format_table(list(_published().values()))
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert table in readme
    assert "optimum" in readme  # the table is described as a lower bound, see README
