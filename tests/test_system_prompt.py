"""The LLM baseline's system prompt states the simulation's real mechanics (follow-up to plan #49).

inference.build_system_prompt() fills every number in from the environment's
constants; these tests check that it does, and that the few numbers that are
literals in the engine or the graders (and so are restated in inference.py)
still match what the environment does.
"""

import pytest

import inference
from apm_env.graders import base_grader, compute_final_score
from apm_env.models import Assignment, ProjectAction, TaskState
from apm_env.policies import HeuristicPolicy
from apm_env.server.environment import AdaptiveProjectManagerEnv

PROMPT = inference.SYSTEM_PROMPT


def test_the_module_prompt_is_the_generated_one():
    assert PROMPT == inference.build_system_prompt()


def test_the_old_wrong_coordination_numbers_are_gone():
    assert "80% with 2" not in PROMPT and "60% with 3" not in PROMPT


@pytest.mark.parametrize("n", [2, 3, 4])
def test_coordination_tax_matches_the_engine(easy_env, n):
    # n identical, rested, ramped-up exact-skill workers on one task
    task = TaskState(id="t", required_skill="frontend", original_effort=10, remaining_effort=10)
    employees = easy_env._project_state.employees[:1] * n
    workers = [e.model_copy(update={"id": f"w{i}"}) for i, e in enumerate(employees)]
    for w in workers:
        w.skills, w.burnout, w.days_on_current_task = ["frontend"], 0.0, 1
        w.available, w.productivity_modifier = True, 1.0
    task.assigned_employees = [w.id for w in workers]
    per_worker = easy_env._calculate_productivity(task, {w.id: w for w in workers}) / n
    assert f"{per_worker:.0%} each with {n} ({n * per_worker:.2f}x one worker)" in PROMPT


def test_score_weights_match_the_base_grader(medium_env):
    policy = HeuristicPolicy()
    obs = medium_env._create_observation()
    for _ in range(6):  # part-way through, so every component is non-trivial
        obs = medium_env.step(policy.act(obs))
    state = medium_env.get_project_state()
    components = {
        "completion": base_grader._compute_completion_score(state),
        "deadline": base_grader._compute_deadline_score(state),
        "budget": base_grader._compute_budget_score(state),
        "team_health": base_grader._compute_team_health_score(state),
        "satisfaction": state.stakeholder_satisfaction,
    }
    weights = inference.SCORE_WEIGHTS
    assert compute_final_score(state) == pytest.approx(
        sum(weights[k] * v for k, v in components.items())
    )
    for name, weight in weights.items():
        assert f"- {weight:g} x {name.replace('_', ' ')}" in PROMPT.replace(
            "stakeholder satisfaction", "satisfaction"
        )


def _day_one_cost(make_env, action: ProjectAction) -> float:
    env = make_env("easy")
    before = env.get_project_state().budget_spent
    env.step(action)
    return env.get_project_state().budget_spent - before


def test_contractor_and_overtime_costs_match_the_engine(make_env):
    rate = make_env("easy")._task_config["daily_burn_rate"]
    base = _day_one_cost(make_env, ProjectAction())
    contractor = _day_one_cost(make_env, ProjectAction(contingency_action="hire_contractor"))
    overtime = _day_one_cost(make_env, ProjectAction(contingency_action="request_overtime"))
    assert contractor - base == pytest.approx(
        rate * (inference.CONTRACTOR_HIRE_FEE_DAYS + inference.CONTRACTOR_DAILY_SHARE)
    )
    assert overtime == pytest.approx(base * (1 + inference.OVERTIME_COST_PREMIUM))
    assert "one-time fee of 2x the daily burn rate plus 50% of it per day" in PROMPT
    assert "+30% staff cost" in PROMPT


def test_the_stated_rules_use_the_environment_constants():
    e = AdaptiveProjectManagerEnv
    expected = [
        f"gains {e.BURNOUT_WORK_RATE:g} burnout per day of work",
        f"plus {e.BURNOUT_OVERTIME_RATE:g} on overtime days",
        f"recovers {e.BURNOUT_RECOVERY_RATE:g} per day idle or away",
        f"Above {e.BURNOUT_PRODUCTIVITY_THRESHOLD:g} they work at "
        f"{e.BURNOUT_PRODUCTIVITY_PENALTY:.0%}",
        f"burnout above {e.PENALTY_BURNOUT_THRESHOLD:g} costs reward",
        f"reaches {e.BURNOUT_COLLAPSE_THRESHOLD:g} burnout",
        f"Productivity x{e.OVERTIME_PRODUCTIVITY_BOOST:g} (capped at "
        f"x{e.OVERTIME_PRODUCTIVITY_CAP:g})",
        f"{e.CONTRACTOR_PRODUCTIVITY:.0%} productivity",
        f"Adds ${e.EMERGENCY_FUNDING_AMOUNT:,.0f} to the budget",
        f"drops by {e.EMERGENCY_FUNDING_SATISFACTION_COST:g}",
        f"at most {e.MAX_REPRIORITIZATIONS} per episode",
        f"first day on a new task runs at {e.RAMP_UP_PENALTY:.0%}",
        f"between {e.EFFORT_UNCERTAINTY_MIN:g}x and {e.EFFORT_UNCERTAINTY_MAX:g}x the estimate",
        f"is below {e.TECH_DEBT_QUALITY_THRESHOLD:g} spawns",
        f"{e.TECH_DEBT_BUG_EFFORT_RATIO:.0%} of its effort "
        f"{e.TECH_DEBT_MIN_DELAY}-{e.TECH_DEBT_MAX_DELAY} days later",
        f"a reward of {e.REWARD_TERMINAL_SCORE / e.REWARD_NORMALIZE_FACTOR:g} x the final score",
    ]
    missing = [text for text in expected if text not in PROMPT]
    assert not missing


def test_the_prompt_follows_the_constants_when_they_change():
    class Tuned(AdaptiveProjectManagerEnv):
        COORDINATION_OVERHEAD = 0.5
        MAX_REPRIORITIZATIONS = 7
        EMERGENCY_FUNDING_AMOUNT = 12345.0
        BURNOUT_COLLAPSE_THRESHOLD = 0.95

    prompt = inference.build_system_prompt(Tuned)
    assert "67% each with 2" in prompt
    assert "at most 7 per episode" in prompt
    assert "$12,345" in prompt
    assert "reaches 0.95 burnout" in prompt


# --- Optional mechanics (plan #94 onwards) -----------------------------------


def test_the_shipped_prompt_describes_no_optional_mechanic():
    assert inference.optional_mechanics(AdaptiveProjectManagerEnv) == []
    assert "11." not in PROMPT
    assert PROMPT.endswith("Reply ONLY with the JSON action, no other text.")


def test_stochastic_risks_are_described_only_when_enabled():
    class Stochastic(AdaptiveProjectManagerEnv):
        STOCHASTIC_RISKS = True

    assert "RANDOM RISKS" not in PROMPT
    prompt = inference.build_system_prompt(Stochastic)
    assert "11. RANDOM RISKS: each project risk happens on its trigger day only with its" in prompt
    assert prompt.endswith("Reply ONLY with the JSON action, no other text.")


def test_the_prompt_follows_a_scenarios_sim_config(monkeypatch):
    # An environment after reset carries its scenario's sim_config
    from apm_env.tasks import TASK_REGISTRY

    make = TASK_REGISTRY["medium"]

    def stochastic():
        config = make()
        config["sim_config"] = {"stochastic_risks": True}
        return config

    monkeypatch.setitem(TASK_REGISTRY, "medium", stochastic)
    env = AdaptiveProjectManagerEnv()
    env.reset(task_id="medium")
    assert "RANDOM RISKS" in inference.build_system_prompt(env)


def test_in_process_runs_send_the_scenarios_own_prompt(monkeypatch):
    import asyncio
    import json
    from types import SimpleNamespace

    from apm_env.tasks import TASK_REGISTRY

    make = TASK_REGISTRY["medium"]

    def stochastic():
        config = make()
        config["sim_config"] = {"stochastic_risks": True}
        return config

    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        content = json.dumps({"assignments": [], "contingency_action": "none"})
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setitem(TASK_REGISTRY, "medium", stochastic)
    asyncio.run(
        inference.run_task(client, inference.InProcessEnvClient(), "medium", max_steps=1)  # type: ignore[arg-type]
    )
    assert "RANDOM RISKS" in calls[0]["messages"][0]["content"]


def test_risk_mitigation_is_described_and_offered_only_when_enabled():
    class Mitigation(AdaptiveProjectManagerEnv):
        RISK_MITIGATION = True
        RISK_MITIGATION_COST = 2500.0

    assert "mitigate_risks" not in PROMPT
    assert "mitigate_risks" not in inference.action_json_schema()["properties"]

    prompt = inference.build_system_prompt(Mitigation)
    assert '11. RISK MITIGATION: "mitigate_risks" lists risk ids' in prompt
    assert "each for $2,500 of budget" in prompt
    assert "keeps 50% of its impact" in prompt
    schema = inference.action_json_schema(Mitigation)
    assert schema["required"][-1] == "mitigate_risks"
    field = schema["properties"]["mitigate_risks"]
    assert (field["type"], field["items"]) == ("array", {"type": "string"})

    class Prevention(Mitigation):
        RISK_MITIGATION_IMPACT = 0.0

    assert "disruption is prevented" in inference.build_system_prompt(Prevention)


def test_the_user_prompt_lists_risks_only_when_asked(medium_env):
    obs = medium_env._create_observation()
    kwargs = dict(
        day=obs.day,
        days_remaining=obs.days_remaining,
        budget_remaining=obs.budget_remaining,
        project_completion=obs.project_completion,
        average_burnout=obs.average_burnout,
        tasks=obs.tasks,
        employees=obs.employees,
        message=obs.message,
    )
    assert "RISKS:" not in inference.build_user_prompt(**kwargs)
    prompt = inference.build_user_prompt(**kwargs, risks=obs.risks)
    assert "RISKS:" in prompt
    assert (
        "  risk_1: Backend developer illness | day 6 | probability=1 | "
        "impact: Backend employee unavailable for 2 days | pending"
    ) in prompt


def test_rest_is_always_described(easy_env):
    # Always available, so always in the prompt and the action schema
    e = AdaptiveProjectManagerEnv
    assert '"rest": []' in PROMPT
    assert f"recover {e.REST_RECOVERY_RATE:g} instead" in PROMPT
    assert "rest" in inference.action_json_schema()["required"]
    # ... and the stated rate is the engine's
    easy_env.step(ProjectAction(assignments=[Assignment(employee_id="emp_2", task_id="task_2")]))
    easy_env.step(ProjectAction(assignments=[Assignment(employee_id="emp_2", task_id="task_2")]))
    before = easy_env._employees_by_id()["emp_2"].burnout
    easy_env.step(ProjectAction(rest=["emp_2"]))
    after = easy_env._employees_by_id()["emp_2"].burnout
    assert before - after == pytest.approx(e.REST_RECOVERY_RATE)
