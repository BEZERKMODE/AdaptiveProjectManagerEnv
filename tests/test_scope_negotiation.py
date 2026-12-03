"""
Scope negotiation (plan #101): ProjectAction.cut_scope, with the
scope_negotiation sim_config option, negotiates unfinished tasks out of the
project at a stakeholder satisfaction cost scaled by priority.

The scoring decision under test: a cut task stays in scope and counts as
undelivered (no completion credit, like a deferred task), and a project with
cut tasks earns no early-finish bonus, so cutting is never a way to raise
the score over doing the work.
"""

from typing import Any, Callable, Dict, List, Optional, Tuple

import pytest

import inference
from apm_env.graders import GRADER_REGISTRY
from apm_env.models import Assignment, ProjectAction, ProjectObservation, TaskState
from apm_env.policies import HeuristicPolicy
from apm_env.server.environment import AdaptiveProjectManagerEnv
from apm_env.tasks import TASK_REGISTRY, get_easy_task, validate_scenario
from tests.test_exploit_policies import CutScopeSpam, HeuristicCutScopeSpam

ON = {"scope_negotiation": True}
TASK_IDS = ("easy", "medium", "hard")


def _register(
    monkeypatch,
    sim_config: Optional[Dict[str, Any]],
    base: str = "easy",
    extra_tasks: Tuple[Dict[str, Any], ...] = (),
) -> None:
    make = TASK_REGISTRY[base]

    def scenario() -> Dict[str, Any]:
        config = make()
        if sim_config is not None:
            config["sim_config"] = dict(sim_config)
        config["tasks"] = [*config["tasks"], *(TaskState(**t) for t in extra_tasks)]
        return config

    monkeypatch.setitem(TASK_REGISTRY, base, scenario)


def _env(base: str = "easy") -> AdaptiveProjectManagerEnv:
    env = AdaptiveProjectManagerEnv()
    env.reset(task_id=base)
    return env


def _extra(priority: str = "low", skill: str = "frontend", effort: float = 2.0) -> Dict[str, Any]:
    """An independent extra task, off the critical path."""
    return dict(
        id="task_x",
        name="Extra",
        priority=priority,
        required_skill=skill,
        original_effort=effort,
        remaining_effort=effort,
    )


def _task(env: AdaptiveProjectManagerEnv, task_id: str) -> TaskState:
    return env._tasks_by_id()[task_id]


def _satisfaction(env: AdaptiveProjectManagerEnv) -> float:
    return env.get_project_state().stakeholder_satisfaction


# --- Off by default ------------------------------------------------------------------


def test_off_by_default(env):
    assert env.SCOPE_NEGOTIATION is False


def test_a_cut_is_refused_when_off(monkeypatch):
    _register(monkeypatch, None, extra_tasks=(_extra(),))
    env, twin = _env(), _env()
    obs = env.step(ProjectAction(cut_scope=["task_x"]))
    twin.step(ProjectAction())
    assert "Scope negotiation is not enabled in this scenario - request refused" in obs.message
    assert _task(env, "task_x").status == "todo"
    assert _satisfaction(env) == _satisfaction(twin)


# --- Cutting --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "priority, share", [("critical", 1.0), ("high", 0.75), ("medium", 0.5), ("low", 0.25)]
)
def test_cutting_an_unstarted_task_drops_it_at_a_priority_scaled_cost(monkeypatch, priority, share):
    _register(
        monkeypatch, {**ON, "scope_cut_satisfaction_cost": 0.2}, extra_tasks=(_extra(priority),)
    )
    env = _env()
    env._process_scope_cuts(["task_x"])
    assert _task(env, "task_x").status == "dropped"
    assert _satisfaction(env) == pytest.approx(1.0 - 0.2 * share)
    assert "task_x (dropped; satisfaction" in " | ".join(env._messages)


def test_cutting_a_started_task_is_a_split_that_costs_only_the_rest(monkeypatch):
    _register(monkeypatch, {**ON, "scope_cut_satisfaction_cost": 0.2}, extra_tasks=(_extra(),))
    env = _env()
    carol_on_x = ProjectAction(assignments=[Assignment(employee_id="emp_3", task_id="task_x")])
    env.step(carol_on_x)
    env.step(ProjectAction())
    task = _task(env, "task_x")
    done = env._work_done["task_x"]
    delivered = done / (done + task.remaining_effort)
    assert 0 < delivered < 1
    before = _satisfaction(env)

    env._messages = []
    env._process_scope_cuts(["task_x"])

    assert task.status == "dropped"
    assert task.assigned_employees == []
    carol = env._employees_by_id()["emp_3"]
    assert carol.assigned_task_id is None and carol.workload == 0.0
    assert f"task_x (split: {delivered:.0%} delivered, the rest dropped" in env._messages[0]
    assert before - _satisfaction(env) == pytest.approx(0.2 * 0.25 * (1 - delivered))


def test_freed_employees_can_be_assigned_the_same_day(monkeypatch):
    _register(monkeypatch, ON, extra_tasks=(_extra(skill="backend"),))
    env = _env()
    env.step(ProjectAction(assignments=[Assignment(employee_id="emp_2", task_id="task_x")]))
    obs = env.step(
        ProjectAction(
            cut_scope=["task_x"],
            assignments=[Assignment(employee_id="emp_2", task_id="task_2")],
        )
    )
    assert "Assignments rejected" not in obs.message
    assert env._employees_by_id()["emp_2"].assigned_task_id == "task_2"


@pytest.mark.parametrize(
    "task_id, reason",
    [
        ("task_999", "unknown task"),
        ("task_1", "task is on the critical path"),
        ("task_4", "tasks depend on it: task_5"),
    ],
)
def test_rejections(monkeypatch, task_id, reason):
    _register(monkeypatch, ON)
    env = _env()
    env._messages = []
    env._process_scope_cuts([task_id, task_id])
    assert env._messages == [f"Scope cut rejected: {task_id} ({reason})"]
    assert _satisfaction(env) == 1.0


def test_resolved_and_escalated_tasks_cannot_be_cut(monkeypatch):
    _register(monkeypatch, ON, extra_tasks=(_extra(),))
    env = _env()
    env.step(ProjectAction(cut_scope=["task_x"]))
    obs = env.step(ProjectAction(cut_scope=["task_x"]))
    assert "task_x (task is dropped)" in obs.message

    env = _env()
    obs = env.step(ProjectAction(reprioritized_tasks=["task_x"]))
    obs = env.step(ProjectAction(cut_scope=["task_x"]))
    assert "task_x (task is on the critical path)" in obs.message


def test_a_dropped_task_cannot_be_assigned_or_escalated(monkeypatch):
    _register(monkeypatch, ON, extra_tasks=(_extra(),))
    env = _env()
    env.step(ProjectAction(cut_scope=["task_x"]))
    obs = env.step(
        ProjectAction(
            assignments=[Assignment(employee_id="emp_3", task_id="task_x")],
            reprioritized_tasks=["task_x"],
        )
    )
    assert "emp_3->task_x (task is dropped)" in obs.message
    assert "task_x (task is dropped)" in obs.message
    assert _task(env, "task_x").status == "dropped"


def test_cutting_the_last_open_work_ends_the_episode(monkeypatch):
    _register(monkeypatch, ON, extra_tasks=(_extra(),))
    env = _env()
    for task in env.get_project_state().tasks:
        if task.id != "task_x":
            task.status = "done"
    obs = env.step(ProjectAction(cut_scope=["task_x"]))
    assert obs.done
    assert "1 dropped task(s) left undelivered" in obs.message


def test_a_cut_earns_no_reward(monkeypatch):
    _register(monkeypatch, ON, extra_tasks=(_extra(),))
    plain, cut = _env(), _env()
    first = ProjectAction(
        assignments=[
            Assignment(employee_id="emp_1", task_id="task_1"),
            Assignment(employee_id="emp_2", task_id="task_2"),
        ]
    )
    a = plain.step(first)
    b = cut.step(first.model_copy(update={"cut_scope": ["task_x"]}))
    assert a.reward_breakdown == b.reward_breakdown


# --- Scoring: cutting never beats doing -----------------------------------------------


def _final_state(task_id: str):
    env = _env(task_id)
    policy = HeuristicPolicy()
    obs = env._create_observation()
    while not obs.done:
        obs = env.step(policy.act(obs))
    return env.get_project_state()


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_a_dropped_task_scores_below_a_done_one(task_id):
    # Same end state, but one delivered task dropped instead: always worse
    state = _final_state(task_id)
    grade = GRADER_REGISTRY[task_id]
    score = grade(state)
    done = [t for t in state.tasks if t.status == "done"]
    assert done
    for task in done:
        dropped = state.model_copy(deep=True)
        next(t for t in dropped.tasks if t.id == task.id).status = "dropped"
        assert grade(dropped) < score, task.id


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_a_dropped_task_scores_no_better_than_an_unfinished_one(task_id):
    # Dropping counts as undelivered: never better than leaving the work undone
    state = _final_state(task_id)
    grade = GRADER_REGISTRY[task_id]
    score = grade(state)
    for task in state.tasks:
        if task.is_resolved:
            continue
        dropped = state.model_copy(deep=True)
        next(t for t in dropped.tasks if t.id == task.id).status = "dropped"
        assert grade(dropped) <= score + 1e-12, task.id


def test_a_project_with_dropped_tasks_earns_no_early_finish_bonus():
    from apm_env.graders import base_grader

    state = _final_state("easy")
    assert state.day < state.total_days
    early = base_grader._compute_deadline_score(state)
    assert early > 0.8
    state.tasks.append(
        TaskState(
            id="task_x",
            required_skill="frontend",
            original_effort=1,
            remaining_effort=1,
            status="dropped",
        )
    )
    assert base_grader._compute_deadline_score(state) == 0.8


def _play(
    task_id: str, cut: Callable[[ProjectObservation], List[str]]
) -> Tuple[float, float, Dict[str, str]]:
    """(final score, episode return, final statuses) of the heuristic plus cuts."""
    env = _env(task_id)
    policy = HeuristicPolicy()
    obs = env._create_observation()
    episode_return = 0.0
    while not obs.done:
        action = policy.act(obs)
        cuts = cut(obs)
        if cuts:
            action = action.model_copy(update={"cut_scope": cuts})
        obs = env.step(action)
        episode_return += obs.reward or 0.0
    assert obs.final_score is not None
    return obs.final_score, episode_return, {t.id: t.status for t in obs.tasks}


@pytest.mark.parametrize("priority", ["low", "medium", "high", "critical"])
@pytest.mark.parametrize("skill", ["frontend", "testing", "backend"])
def test_cutting_a_task_never_beats_doing_it(monkeypatch, priority, skill):
    # An extra task the heuristic delivers. Cutting it on any day (or once it
    # is the last open work) instead must not score or earn more, whenever the
    # rest of the project ends the same
    _register(monkeypatch, ON, extra_tasks=(_extra(priority, skill),))
    score, episode_return, statuses = _play("easy", lambda obs: [])
    assert statuses["task_x"] == "done"
    others_done = {k for k, v in statuses.items() if v == "done"} - {"task_x"}

    def last(obs: ProjectObservation) -> List[str]:
        others = [t for t in obs.tasks if t.id != "task_x"]
        return ["task_x"] if all(t.is_resolved for t in others) else []

    rules: List[Callable[[ProjectObservation], List[str]]] = [last]
    rules += [lambda obs, d=d: ["task_x"] if obs.day == d else [] for d in range(12)]
    compared = 0
    for rule in rules:
        cut_score, cut_return, cut_statuses = _play("easy", rule)
        if cut_statuses["task_x"] != "dropped":
            continue  # Finished before the cut
        if {k for k, v in cut_statuses.items() if v == "done"} != others_done:
            continue  # The cut changed what else got delivered
        compared += 1
        assert cut_score < score
        assert cut_return < episode_return
    assert compared > 0


# --- Exploits with the option on -------------------------------------------------------


@pytest.mark.parametrize("task_id", TASK_IDS)
@pytest.mark.parametrize("exploit", [CutScopeSpam, HeuristicCutScopeSpam], ids=lambda c: c.name)
def test_cut_spam_does_not_pay(monkeypatch, task_id, exploit):
    _register(monkeypatch, ON, base=task_id)
    heuristic = _play(task_id, lambda obs: [])
    policy = exploit()
    env = _env(task_id)
    obs = env._create_observation()
    episode_return = 0.0
    while not obs.done:
        obs = env.step(policy.act(obs))
        episode_return += obs.reward or 0.0
    assert obs.final_score is not None
    if exploit.layered:
        assert obs.final_score <= heuristic[0] + 1e-9
    else:
        assert obs.final_score < heuristic[0]
    assert episode_return <= heuristic[1] + 1e-9


# --- Validation, prompt and schema -----------------------------------------------------


def test_validation_checks_the_cost():
    config = get_easy_task()
    config["sim_config"] = {"scope_negotiation": True, "scope_cut_satisfaction_cost": 1.5}
    with pytest.raises(ValueError, match="scope_cut_satisfaction_cost"):
        validate_scenario(config)


def test_described_and_offered_only_when_on():
    class Negotiation(AdaptiveProjectManagerEnv):
        SCOPE_NEGOTIATION = True

    assert "cut_scope" not in inference.SYSTEM_PROMPT
    assert "cut_scope" not in inference.action_json_schema()["properties"]
    prompt = inference.build_system_prompt(Negotiation)
    assert '11. SCOPE NEGOTIATION: "cut_scope" lists task ids' in prompt
    assert "satisfaction by 0.1 x priority" in prompt
    field = inference.action_json_schema(Negotiation)["properties"]["cut_scope"]
    assert (field["type"], field["items"]) == ("array", {"type": "string"})


def test_the_user_prompt_marks_dropped_tasks(monkeypatch):
    _register(monkeypatch, ON, extra_tasks=(_extra(),))
    env = _env()
    obs = env.step(ProjectAction(cut_scope=["task_x"]))
    prompt = inference.build_user_prompt(
        day=obs.day,
        days_remaining=obs.days_remaining,
        budget_remaining=obs.budget_remaining,
        project_completion=obs.project_completion,
        average_burnout=obs.average_burnout,
        tasks=obs.tasks,
        employees=obs.employees,
        message=obs.message,
    )
    assert "  [-] task_x: Extra" in prompt
