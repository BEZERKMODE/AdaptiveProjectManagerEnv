"""
Several stakeholders with conflicting priorities (plan #103).

A scenario may define stakeholders, each with weights over the tasks they
care about. Each one's satisfaction follows their own weighted progress by the
usual daily rule, and the project's stakeholder_satisfaction (used by the
grader) is their influence-weighted mean. Without stakeholders nothing
changes.
"""

from typing import Any, Dict, List

import pytest

import inference
from apm_env.models import Assignment, ProjectAction, StakeholderState
from apm_env.policies import HeuristicPolicy
from apm_env.server.engine.stakeholders import aggregate_satisfaction
from apm_env.server.environment import AdaptiveProjectManagerEnv
from apm_env.tasks import TASK_REGISTRY, get_easy_task, validate_scenario
from apm_env.tasks.loader import build_scenario, scenario_path

# easy: task_1 (ui_design, 2d) and task_3 (frontend, 3d) are the design track,
# task_2 (backend, 3d) and task_4 (database, 2d) the backend track
DESIGN = {"id": "design", "name": "Head of Design", "influence": 1.0, "tasks": {"task_1": 1.0}}
BACKEND = {
    "id": "platform",
    "name": "Head of Platform",
    "influence": 3.0,
    "tasks": {"task_2": 2.0, "task_4": 1.0},
}
ALICE_ON_TASK_1 = Assignment(employee_id="emp_1", task_id="task_1")
BOB_ON_TASK_2 = Assignment(employee_id="emp_2", task_id="task_2")


def _register(
    monkeypatch,
    stakeholders: List[Dict[str, Any]],
    base: str = "easy",
    sim_config: Dict[str, Any] = {},
) -> None:
    make = TASK_REGISTRY[base]

    def scenario() -> Dict[str, Any]:
        config = make()
        config["stakeholders"] = [dict(s) for s in stakeholders]
        if sim_config:
            config["sim_config"] = dict(sim_config)
        return config

    monkeypatch.setitem(TASK_REGISTRY, base, scenario)


def _env(base: str = "easy") -> AdaptiveProjectManagerEnv:
    env = AdaptiveProjectManagerEnv()
    env.reset(task_id=base)
    return env


def _by_id(env: AdaptiveProjectManagerEnv) -> Dict[str, StakeholderState]:
    return {s.id: s for s in env.get_project_state().stakeholders}


def _play(env: AdaptiveProjectManagerEnv) -> float:
    policy = HeuristicPolicy()
    obs = env._create_observation()
    while not obs.done:
        obs = env.step(policy.act(obs))
    assert obs.final_score is not None
    return obs.final_score


# --- Without stakeholders ---------------------------------------------------------------


def test_shipped_scenarios_have_no_stakeholders(env):
    assert env.get_project_state().stakeholders == []
    assert env._create_observation().stakeholders == []


@pytest.mark.parametrize("base", ["easy", "medium", "hard"])
def test_one_stakeholder_on_the_critical_path_matches_the_default(monkeypatch, base):
    # The implicit stakeholder made explicit (weight 1 on every critical-path
    # task, including those added by events) behaves exactly the same
    config = TASK_REGISTRY[base]()
    tasks = [*config["tasks"]]
    tasks += [e["task"] for e in config["scheduled_events"] if e["type"] == "add_task"]
    critical = {
        (t["id"] if isinstance(t, dict) else t.id): 1.0
        for t in tasks
        if (t["is_critical_path"] if isinstance(t, dict) else t.is_critical_path)
    }
    plain = _env(base)
    expected = _play(plain)
    satisfaction = plain.get_project_state().stakeholder_satisfaction

    _register(monkeypatch, [{"id": "sponsor", "tasks": critical}], base=base)
    env = _env(base)
    assert _play(env) == pytest.approx(expected)
    assert env.get_project_state().stakeholder_satisfaction == pytest.approx(satisfaction)


# --- Several stakeholders ----------------------------------------------------------------


def test_each_stakeholder_follows_their_own_progress(monkeypatch):
    _register(monkeypatch, [DESIGN, BACKEND])
    env = _env()
    # Only the design work: Alice finishes task_1 (2 days, with ramp-up 3)
    while env._tasks_by_id()["task_1"].status != "done":
        env.step(ProjectAction(assignments=[ALICE_ON_TASK_1]))
    day = env.get_project_state().day
    stakeholders = _by_id(env)

    assert env._stakeholder_progress(stakeholders["design"]) == 1.0
    assert env._stakeholder_progress(stakeholders["platform"]) == 0.0
    # Design was behind until its task was done, then recovered; platform
    # fell behind every day by 0.1 x (day / total_days)
    total = env.get_project_state().total_days
    platform = 1.0
    for d in range(1, day + 1):
        platform -= 0.1 * d / total
    assert stakeholders["platform"].satisfaction == pytest.approx(platform)
    assert stakeholders["design"].satisfaction > stakeholders["platform"].satisfaction


def test_the_projects_satisfaction_is_the_influence_weighted_mean(monkeypatch):
    _register(monkeypatch, [DESIGN, BACKEND])
    env = _env()
    for _ in range(4):
        env.step(ProjectAction(assignments=[ALICE_ON_TASK_1]))
    s = _by_id(env)
    expected = (1.0 * s["design"].satisfaction + 3.0 * s["platform"].satisfaction) / 4.0
    assert env.get_project_state().stakeholder_satisfaction == pytest.approx(expected)
    assert aggregate_satisfaction(list(s.values())) == pytest.approx(expected)


def test_priorities_conflict_serving_the_influential_stakeholder_pays_more(monkeypatch):
    def satisfaction_after(assignment: Assignment) -> float:
        _register(monkeypatch, [DESIGN, BACKEND])
        env = _env()
        for _ in range(5):
            env.step(ProjectAction(assignments=[assignment]))
        monkeypatch.undo()
        return env.get_project_state().stakeholder_satisfaction

    assert satisfaction_after(BOB_ON_TASK_2) > satisfaction_after(ALICE_ON_TASK_1)


def test_task_weights_count_with_the_tasks_effort(monkeypatch):
    _register(monkeypatch, [BACKEND])
    env = _env()
    tasks = env._tasks_by_id()
    tasks["task_4"].status = "done"
    platform = _by_id(env)["platform"]
    # task_2: weight 2 x 3 days; task_4: weight 1 x 2 days
    assert env._stakeholder_progress(platform) == pytest.approx(2 / (6 + 2))


def test_a_scenario_can_set_initial_satisfaction(monkeypatch):
    _register(monkeypatch, [{**DESIGN, "satisfaction": 0.5}, BACKEND])
    env = _env()
    assert env.get_project_state().stakeholder_satisfaction == pytest.approx((0.5 + 3.0) / 4.0)


def test_emergency_funding_upsets_everyone(monkeypatch):
    _register(monkeypatch, [DESIGN, BACKEND])
    env = _env()
    env._project.overtime_active = False
    env._apply_contingency("request_emergency_funding")
    cost = env.EMERGENCY_FUNDING_SATISFACTION_COST
    assert all(s.satisfaction == pytest.approx(1 - cost) for s in _by_id(env).values())
    assert env.get_project_state().stakeholder_satisfaction == pytest.approx(1 - cost)


def test_a_scope_cut_upsets_only_those_who_care(monkeypatch):
    extra = {
        "id": "task_x",
        "name": "Extra",
        "priority": "low",
        "required_skill": "frontend",
        "original_effort": 2.0,
        "remaining_effort": 2.0,
    }
    make = TASK_REGISTRY["easy"]

    def scenario() -> Dict[str, Any]:
        config = make()
        config["tasks"] = [*config["tasks"], extra]
        config["stakeholders"] = [
            {**DESIGN, "tasks": {"task_1": 1.0, "task_x": 1.0}},
            BACKEND,
        ]
        config["sim_config"] = {"scope_negotiation": True}
        return config

    monkeypatch.setitem(TASK_REGISTRY, "easy", scenario)
    env = _env()
    env._process_scope_cuts(["task_x"])
    s = _by_id(env)
    cost = env.SCOPE_CUT_SATISFACTION_COST * 0.25
    assert s["design"].satisfaction == pytest.approx(1 - cost)
    assert s["platform"].satisfaction == 1.0
    assert env.get_project_state().stakeholder_satisfaction == pytest.approx(1 - cost / 4)


def test_the_observation_reports_each_stakeholder(monkeypatch):
    _register(monkeypatch, [DESIGN, BACKEND])
    env = _env()
    obs = env.step(ProjectAction(assignments=[BOB_ON_TASK_2]))
    assert [s.id for s in obs.stakeholders] == ["design", "platform"]
    assert obs.stakeholders[1].satisfaction == _by_id(env)["platform"].satisfaction
    # A copy: changing the observation doesn't change the project
    obs.stakeholders[0].satisfaction = 0.0
    assert _by_id(env)["design"].satisfaction != 0.0


def test_failure_settlement_updates_every_stakeholder(monkeypatch):
    _register(monkeypatch, [DESIGN, BACKEND])
    env = _env()
    before = {s.id: s.satisfaction for s in _by_id(env).values()}
    env._settle_remaining_days("stall")
    after = _by_id(env)
    assert all(after[k].satisfaction < before[k] for k in before)
    assert env.get_project_state().stakeholder_satisfaction == pytest.approx(
        aggregate_satisfaction(list(after.values()))
    )


# --- Validation and loading ------------------------------------------------------------


@pytest.mark.parametrize(
    "stakeholders, message",
    [
        ([DESIGN, DESIGN], "stakeholder id 'design' is used by 2 stakeholders"),
        ([{**DESIGN, "tasks": {}}], "needs a non-empty mapping of task ids to weights"),
        ([{**DESIGN, "tasks": {"task_99": 1.0}}], "weights unknown task 'task_99'"),
        ([{**DESIGN, "tasks": {"task_1": 0}}], "has weight 0 for 'task_1'"),
        ([{**DESIGN, "influence": 0}], "has influence 0"),
        ([{**DESIGN, "satisfaction": 2}], "has satisfaction 2"),
    ],
)
def test_validation(stakeholders, message):
    config = get_easy_task()
    config["stakeholders"] = stakeholders
    with pytest.raises(ValueError, match=message):
        validate_scenario(config)


def test_stakeholders_may_weight_tasks_added_by_events():
    import yaml

    data = yaml.safe_load(scenario_path("hard").read_text(encoding="utf-8"))
    data["stakeholders"] = [{"id": "compliance", "tasks": {"task_17": 1.0}}]
    config = build_scenario(data)
    assert isinstance(config["stakeholders"][0], StakeholderState)


def test_the_loader_rejects_unknown_stakeholder_fields():
    import yaml

    data = yaml.safe_load(scenario_path("easy").read_text(encoding="utf-8"))
    data["stakeholders"] = [{**DESIGN, "mood": "grumpy"}]
    with pytest.raises(ValueError, match=r"stakeholders\[0\] has unknown field\(s\): mood"):
        build_scenario(data)


# --- Prompt ------------------------------------------------------------------------------


def test_the_prompt_describes_and_lists_stakeholders_only_when_defined(monkeypatch):
    assert "STAKEHOLDERS" not in inference.SYSTEM_PROMPT
    assert "STAKEHOLDERS" not in inference.build_system_prompt(_env())

    _register(monkeypatch, [DESIGN, BACKEND])
    env = _env()
    assert "11. STAKEHOLDERS: this project has several stakeholders" in (
        inference.build_system_prompt(env)
    )
    obs = env._create_observation()
    prompt = inference.build_user_prompt(
        day=obs.day,
        days_remaining=obs.days_remaining,
        budget_remaining=obs.budget_remaining,
        project_completion=obs.project_completion,
        average_burnout=obs.average_burnout,
        tasks=obs.tasks,
        employees=obs.employees,
        message=obs.message,
        stakeholders=obs.stakeholders,
    )
    assert (
        "  platform: Head of Platform | influence=3 | satisfaction=1.00 | "
        "cares about {task_2: 2, task_4: 1}"
    ) in prompt
