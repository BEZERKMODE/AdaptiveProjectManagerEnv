"""Manual-play controls and the end-of-game score breakdown (plan #124)."""

import asyncio

import pytest

from apm_env.graders import compute_final_score
from apm_env.models import ProjectObservation, TaskState
from apm_env.policies import HeuristicPolicy
from apm_env.server.custom_gradio_ui import build_gradio_ui
from apm_env.server.environment import AdaptiveProjectManagerEnv
from apm_env.server.ui_core import (
    LocalManager,
    build_action_data,
    cuttable_tasks,
    scenario_options,
    score_breakdown,
    score_html,
)
from apm_env.tasks import TASK_REGISTRY

ALL_ON = {
    "risk_mitigation": True,
    "contractor_release": True,
    "scope_negotiation": True,
    "quality_tracking": True,
}
# Positions in update_ui_components' return value (see ui_outputs in the UI).
MITIGATE, RELEASE, CUT, SCORE = 14, 15, 16, 17


def _handlers(web_manager=None):
    demo = build_gradio_ui(web_manager)
    return {f.fn.__name__: f.fn for f in demo.fns.values() if f.fn}


def _enable(monkeypatch, task_id="easy", extra_task=False, **options):
    make = TASK_REGISTRY[task_id]

    def scenario():
        config = make()
        config["sim_config"] = {**(config.get("sim_config") or {}), **options}
        if extra_task:  # an independent, off-critical-path task: the one that can be cut
            config["tasks"] = [
                *config["tasks"],
                TaskState(
                    id="task_x",
                    name="Extra",
                    priority="low",
                    required_skill="frontend",
                    original_effort=2.0,
                    remaining_effort=2.0,
                ),
            ]
        return config

    monkeypatch.setitem(TASK_REGISTRY, task_id, scenario)


def _game_obs(obs):
    return ProjectObservation.model_validate(
        {k: v for k, v in obs.items() if not k.startswith("ui_")}
    )


def _play_to_the_end(handlers, task_id="easy", seed=0):
    obs, history = asyncio.run(handlers["reset_env"](task_id, seed, []))
    policy = HeuristicPolicy()
    policy.reset()
    while not obs.get("done"):
        action = policy.act(_game_obs(obs))
        rows = [[a.employee_id, "", a.task_id] for a in action.assignments]
        obs, history = asyncio.run(
            handlers["execute_day_cycle"](
                rows, action.contingency_action, [], task_id, seed, obs, history
            )
        )
    return obs, history


def test_options_default_to_off_for_the_shipped_scenarios():
    for task_id in ("easy", "hard", "generated_expert"):
        assert not any(scenario_options(task_id).values())


def test_options_follow_the_scenario(monkeypatch):
    _enable(monkeypatch, scope_negotiation=True, quality_tracking=True)
    assert scenario_options("easy") == {
        "risk_mitigation": False,
        "contractor_release": False,
        "scope_negotiation": True,
        "quality_tracking": True,
    }


def test_action_data_covers_every_manual_field_and_gates_the_optional_ones():
    args = ([{"employee_id": "e1", "task_id": "t1"}], "request_overtime", ["t2"], ["e2"])
    off = build_action_data(*args, ["r1"], True, ["t3"], {})
    assert off == {
        "assignments": [{"employee_id": "e1", "task_id": "t1"}],
        "reprioritized_tasks": ["t2"],
        "contingency_action": "request_overtime",
        "rest": ["e2"],
    }
    on = build_action_data(*args, ["r1"], True, ["t3"], ALL_ON)
    assert on["mitigate_risks"] == ["r1"] and on["release_contractor"] is True
    assert on["cut_scope"] == ["t3"]
    assert build_action_data([])["contingency_action"] == "none"


def test_gated_controls_are_hidden_unless_the_scenario_enables_them(monkeypatch):
    handlers = _handlers()
    hidden = handlers["preview_scenario"]("easy", 0)
    assert [hidden[i]["visible"] for i in (MITIGATE, RELEASE, CUT)] == [False] * 3
    _enable(
        monkeypatch,
        extra_task=True,
        risk_mitigation=True,
        scope_negotiation=True,
        contractor_release=True,
    )
    shown = handlers["preview_scenario"]("easy", 0)
    assert [shown[i]["visible"] for i in (MITIGATE, RELEASE, CUT)] == [True] * 3
    assert shown[CUT]["choices"]  # the unresolved tasks to cut


def test_rest_and_scope_cuts_reach_the_environment(monkeypatch):
    _enable(monkeypatch, extra_task=True, scope_negotiation=True)
    manager = LocalManager()
    handlers = _handlers(manager)
    obs, history = asyncio.run(handlers["reset_env"]("easy", 0, []))
    sleeper = obs["employees"][0]["id"]
    victim = "task_x"
    assert cuttable_tasks(obs) == [victim]
    obs, history = asyncio.run(
        handlers["execute_day_cycle"](
            [], "none", [], "easy", 0, obs, history, [sleeper], [], False, [victim]
        )
    )
    assert next(t for t in obs["tasks"] if t["id"] == victim)["status"] == "dropped"
    assert obs["ui_options"]["scope_negotiation"] is True


def test_refused_options_are_not_sent(monkeypatch):
    """Without the option the cut control is hidden and its value never reaches the action."""
    handlers = _handlers(LocalManager())
    obs, history = asyncio.run(handlers["reset_env"]("easy", 0, []))
    victim = obs["tasks"][0]["id"]
    obs, _ = asyncio.run(
        handlers["execute_day_cycle"](
            [], "none", [], "easy", 0, obs, history, [], ["r1"], True, [victim]
        )
    )
    assert next(t for t in obs["tasks"] if t["id"] == victim)["status"] != "dropped"
    assert "refused" not in obs["message"].lower()


@pytest.mark.parametrize("task_id", ["easy", "medium", "hard", "generated_medium"])
def test_episode_end_shows_the_score_breakdown(task_id):
    obs, _ = _play_to_the_end(_handlers(LocalManager()), task_id)
    score = obs["ui_score"]
    assert score["final_score"] == obs["final_score"]
    # components + the scenario grader's adjustment add up to the final score
    assert score["base_score"] + score["adjustment"] == pytest.approx(score["final_score"])
    assert score["terminal_reward"] > 0 and score["episode_return"] is not None
    html = score_html(score)
    for word in ("EPISODE COMPLETE", "Completion", "Deadline", "Settlement", "Terminal reward"):
        assert word in html


def test_base_grader_components_reproduce_the_base_score():
    """The mirrored weights match graders.compute_final_score (guards against drift)."""
    env = AdaptiveProjectManagerEnv()
    obs = env.reset(task_id="generated_medium")
    policy = HeuristicPolicy()
    policy.reset()
    while not obs.done:
        obs = env.step(policy.act(obs))
    breakdown = score_breakdown(env.get_project_state(), {"final_score": None})
    assert breakdown["base_score"] == pytest.approx(compute_final_score(env.get_project_state()))
    assert breakdown["adjustment"] == pytest.approx(0.0)


def test_quality_appears_in_the_breakdown_when_enabled(monkeypatch):
    _enable(monkeypatch, "mobile_app_launch", quality_tracking=True)
    obs, _ = _play_to_the_end(_handlers(LocalManager()), "mobile_app_launch")
    score = obs["ui_score"]
    assert score["quality"] is not None
    assert "Quality" in score_html(score) and "escaped bugs" in score_html(score)
    assert score["adjustment"] == pytest.approx(0.0)


def test_settlement_is_explained():
    state = AdaptiveProjectManagerEnv()
    state.reset(task_id="easy")
    breakdown = score_breakdown(
        state.get_project_state(),
        {
            "final_score": 0.2,
            "settlement": {
                "reason": "budget_exhausted",
                "days": 4,
                "cost": 1200.0,
                "satisfaction_before": 0.9,
                "satisfaction_after": 0.7,
            },
        },
    )
    html = score_html(breakdown)
    assert "budget_exhausted" in html and "4 remaining days" in html


def test_no_breakdown_before_the_episode_ends():
    assert "appears when the episode ends" in score_html(None)


def test_risk_mitigation_and_release_reach_the_environment(monkeypatch):
    _enable(monkeypatch, "medium", risk_mitigation=True, contractor_release=True)
    handlers = _handlers(LocalManager())
    obs, history = asyncio.run(handlers["reset_env"]("medium", 0, []))
    panels = handlers["update_ui_components"](obs, history)
    risk = panels[MITIGATE]["choices"][0]
    budget = obs["budget_remaining"]
    obs, _ = asyncio.run(
        handlers["execute_day_cycle"](
            [], "none", [], "medium", 0, obs, history, [], [risk], True, []
        )
    )
    message = obs["message"].lower()
    assert "not enabled" not in message  # both requests reached an environment that allows them
    assert f"mitigated risk(s): {risk}" in message and obs["budget_remaining"] < budget
    assert "no contractor on the team" in message  # the release was considered
