"""
Partial-observability mode (plan #104).

With the partial_observability sim_config option, observations show each
task's effort as a noisy estimate (true effort x a fixed, seeded factor per
task) and hide risks until they happen. The simulation, the reward and the
grader keep the true values, and nothing in the observation (fields,
message, reward breakdown, metadata) gives the true efforts away.
"""

import json
from typing import Any, Dict, List, Optional

import pytest

import inference
from apm_env.models import Assignment, ProjectAction, ProjectObservation
from apm_env.policies import HeuristicPolicy
from apm_env.server.environment import AdaptiveProjectManagerEnv
from apm_env.tasks import TASK_REGISTRY, get_easy_task, validate_scenario

ON = {"partial_observability": True}
TASK_IDS = ("easy", "medium", "hard")


def _register(monkeypatch, sim_config: Optional[Dict[str, Any]], base: str = "easy") -> None:
    make = TASK_REGISTRY[base]

    def scenario() -> Dict[str, Any]:
        config = make()
        if sim_config is not None:
            config["sim_config"] = dict(sim_config)
        return config

    monkeypatch.setitem(TASK_REGISTRY, base, scenario)


def _env(base: str = "easy") -> AdaptiveProjectManagerEnv:
    env = AdaptiveProjectManagerEnv()
    env.reset(task_id=base)
    return env


def _true_tasks(env: AdaptiveProjectManagerEnv):
    return env._tasks_by_id()


# --- Off by default ------------------------------------------------------------------


def test_off_by_default(env):
    assert env.PARTIAL_OBSERVABILITY is False
    obs = env._create_observation()
    true = _true_tasks(env)
    for task in obs.tasks:
        assert task.remaining_effort == true[task.id].remaining_effort
        assert task.original_effort == true[task.id].original_effort
    assert len(obs.risks) == len(env.get_project_state().risks)


# --- Noisy estimates -----------------------------------------------------------------


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_efforts_are_shown_at_a_fixed_factor_per_task(monkeypatch, task_id):
    _register(monkeypatch, {**ON, "observation_noise": 0.3}, base=task_id)
    env = _env(task_id)
    policy = HeuristicPolicy()
    obs = env._create_observation()
    factors: Dict[str, float] = {}
    while not obs.done:
        true = _true_tasks(env)
        for task in obs.tasks:
            real = true[task.id]
            factor = task.original_effort / real.original_effort
            assert 0.7 <= factor <= 1.3
            assert factor != pytest.approx(1.0, abs=1e-9)
            # The same factor every day, for the original and remaining effort
            assert factors.setdefault(task.id, factor) == pytest.approx(factor)
            assert task.remaining_effort == pytest.approx(real.remaining_effort * factor)
        obs = env.step(policy.act(obs))


def test_the_factors_are_seeded(monkeypatch):
    _register(monkeypatch, ON, base="medium")
    first = _env("medium")._create_observation().tasks
    second = _env("medium")._create_observation().tasks
    assert [t.remaining_effort for t in first] == [t.remaining_effort for t in second]


def test_no_noise_shows_the_true_values(monkeypatch):
    _register(monkeypatch, {**ON, "observation_noise": 0.0})
    env = _env()
    obs = env._create_observation()
    true = _true_tasks(env)
    assert all(t.remaining_effort == true[t.id].remaining_effort for t in obs.tasks)


def test_project_completion_uses_the_estimates(monkeypatch):
    _register(monkeypatch, ON)
    env = _env()
    env._tasks_by_id()["task_1"].status = "done"
    obs = env._create_observation()
    estimates = {t.id: t.original_effort for t in obs.tasks}
    assert obs.project_completion == pytest.approx(estimates["task_1"] / sum(estimates.values()))


# --- Hidden risks --------------------------------------------------------------------


def test_risks_are_hidden_until_they_happen(monkeypatch):
    _register(monkeypatch, ON, base="medium")
    env = _env("medium")
    obs = env._create_observation()
    assert obs.risks == []
    while obs.day < 6:  # risk_1 fires on day 6
        obs = env.step(ProjectAction())
    assert [r.id for r in obs.risks] == ["risk_1"]
    assert obs.risks[0].triggered and obs.risks[0].impact == ""


def test_a_risk_that_does_not_happen_stays_hidden(monkeypatch):
    _register(monkeypatch, {**ON, "stochastic_risks": True}, base="medium")
    make = TASK_REGISTRY["medium"]

    def unlikely() -> Dict[str, Any]:
        config = make()
        for risk in config["risks"]:
            risk.probability = 0.0
        return config

    monkeypatch.setitem(TASK_REGISTRY, "medium", unlikely)
    env = _env("medium")
    obs = env._create_observation()
    while not obs.done:
        obs = env.step(ProjectAction())
        assert obs.risks == []
        assert "did not materialize" not in obs.message
        assert "Backend developer illness" not in obs.message


def test_hidden_risks_cannot_be_probed_by_mitigation(monkeypatch):
    _register(monkeypatch, {**ON, "risk_mitigation": True}, base="medium")
    env = _env("medium")
    obs = env.step(ProjectAction(mitigate_risks=["risk_1", "risk_999"]))
    # A hidden risk is rejected exactly like an unknown id, at no cost
    assert "risk_1 (unknown risk)" in obs.message
    assert "risk_999 (unknown risk)" in obs.message
    assert not env.get_project_state().risks[0].mitigated


# --- Nothing leaks ----------------------------------------------------------------------


EVERYTHING_ON = {
    **ON,
    "stochastic_risks": True,
    "risk_mitigation": True,
    "scope_negotiation": True,
    "quality_tracking": True,
}


def _hidden_values(env: AdaptiveProjectManagerEnv) -> List[str]:
    """repr() of every true effort that the noise hides (distinctive floats only)."""
    values = []
    for task in env.get_project_state().tasks:
        for value in (task.remaining_effort, task.original_effort):
            if value and value != int(value):
                values.append(repr(value))
    return values


def _hidden_risk_words(env: AdaptiveProjectManagerEnv) -> List[str]:
    words = []
    for risk in env.get_project_state().risks:
        if not risk.triggered:
            words += [risk.id, risk.name]
    return [w for w in words if w]


def _check_no_leak(env: AdaptiveProjectManagerEnv, obs: ProjectObservation) -> None:
    dump = obs.model_dump_json()
    for value in _hidden_values(env):
        assert value not in dump, value
    for word in _hidden_risk_words(env):
        # A probed id is only echoed back as unknown, like any made-up id
        assert word not in dump.replace(f"{word} (unknown risk)", ""), word
    for risk in obs.risks:
        assert risk.triggered and risk.impact == ""
    true = _true_tasks(env)
    for task in obs.tasks:
        real = true[task.id]
        if real.remaining_effort:
            assert task.remaining_effort != real.remaining_effort
        assert task.original_effort != real.original_effort
    assert set(obs.reward_breakdown) == set(env.REWARD_COMPONENTS)
    assert set(obs.metadata) <= {
        "scoring_version",
        "raw_reward",
        "reward_breakdown",
        "final_score",
        "settlement",
    }
    # Scenario-written effort figures are not shown
    assert "(+2 effort)" not in obs.message and "(+3 effort" not in obs.message


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_nothing_leaks_the_true_values(monkeypatch, task_id):
    _register(monkeypatch, EVERYTHING_ON, base=task_id)
    env = _env(task_id)
    policy = HeuristicPolicy()
    obs = env._create_observation()
    _check_no_leak(env, obs)
    day = 0
    while not obs.done:
        action = policy.act(obs)
        day += 1
        if day == 3:  # Probe every risk, and cut whatever can be cut
            action = action.model_copy(
                update={
                    "mitigate_risks": [r.id for r in env.get_project_state().risks],
                    "cut_scope": [t.id for t in obs.tasks if not t.is_critical_path],
                }
            )
        obs = env.step(action)
        _check_no_leak(env, obs)


def test_effort_messages_use_the_estimates(monkeypatch):
    _register(monkeypatch, ON, base="medium")
    env = _env("medium")
    policy = HeuristicPolicy()
    obs = env._create_observation()
    seen_reveal = seen_increase = False
    while not obs.done:
        obs = env.step(policy.act(obs))
        for part in obs.message.split(" | "):
            if "than estimated (effort:" in part:
                seen_reveal = True
                name = part.split("'")[1]
                task = next(t for t in obs.tasks if t.name == name)
                assert f"(effort: {task.original_effort:.1f} ->" in part
            if "needs more effort than estimated (about +" in part:
                seen_increase = True
                factor = env._observed_effort_factor("task_6")
                assert f"(about +{2.0 * factor:.1f} effort)" in part
    assert seen_reveal and seen_increase


def test_a_split_does_not_report_the_delivered_share(monkeypatch):
    _register(monkeypatch, {**ON, "scope_negotiation": True})
    make = TASK_REGISTRY["easy"]

    def with_extra() -> Dict[str, Any]:
        config = make()
        extra = {
            "id": "task_x",
            "name": "Extra",
            "priority": "low",
            "required_skill": "frontend",
            "original_effort": 3.0,
            "remaining_effort": 3.0,
        }
        config["tasks"] = [*config["tasks"], extra]
        return config

    monkeypatch.setitem(TASK_REGISTRY, "easy", with_extra)
    env = _env()
    env.step(ProjectAction(assignments=[Assignment(employee_id="emp_3", task_id="task_x")]))
    obs = env.step(ProjectAction(cut_scope=["task_x"]))
    assert "task_x (split: the work done is delivered, the rest dropped)" in obs.message
    assert "%" not in obs.message


# --- The truth still drives the simulation and the score ---------------------------------


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_the_same_actions_give_the_same_outcome(monkeypatch, task_id):
    # Record the heuristic's actions with full information, replay them blind
    env = _env(task_id)
    policy = HeuristicPolicy()
    obs = env._create_observation()
    actions, rewards = [], []
    while not obs.done:
        action = policy.act(obs)
        actions.append(action)
        obs = env.step(action)
        rewards.append(obs.reward)
    score = obs.final_score

    _register(monkeypatch, ON, base=task_id)
    blind = _env(task_id)
    for action, reward in zip(actions, rewards):
        obs = blind.step(action)
        assert obs.reward == pytest.approx(reward)
    assert obs.done and obs.final_score == pytest.approx(score)
    assert blind.get_project_state().model_dump() == env.get_project_state().model_dump()


# --- Validation, prompt -------------------------------------------------------------------


def test_validation_checks_the_noise():
    config = get_easy_task()
    config["sim_config"] = {"partial_observability": True, "observation_noise": 1.0}
    with pytest.raises(ValueError, match="observation_noise"):
        validate_scenario(config)


def test_described_only_when_on():
    class Blind(AdaptiveProjectManagerEnv):
        PARTIAL_OBSERVABILITY = True
        OBSERVATION_NOISE = 0.2

    assert "PARTIAL OBSERVABILITY" not in inference.SYSTEM_PROMPT
    prompt = inference.build_system_prompt(Blind)
    assert "11. PARTIAL OBSERVABILITY: effort figures are estimates." in prompt
    assert "a fixed factor between 0.8 and 1.2" in prompt


def test_the_observation_survives_json(monkeypatch):
    _register(monkeypatch, ON)
    obs = _env().step(ProjectAction())
    assert json.loads(obs.model_dump_json())["tasks"][0]["remaining_effort"] > 0
