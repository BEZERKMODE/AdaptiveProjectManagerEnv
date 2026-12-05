"""Procedurally generated scenarios (tasks/generator.py, plan #106)."""

import warnings

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from apm_env.graders import GRADER_REGISTRY
from apm_env.graders.base_grader import compute_final_score
from apm_env.policies import HeuristicPolicy, IdlePolicy, RandomPolicy, run_episode
from apm_env.server.environment import AdaptiveProjectManagerEnv
from apm_env.tasks import TASK_REGISTRY, validate_scenario
from apm_env.tasks.generator import (
    DIFFICULTIES,
    GeneratorSettings,
    generate_scenario,
    generate_scenario_data,
    settings_for,
)
from apm_env.tasks.skills import KNOWN_SKILLS

GENERATED_IDS = ("generated", "generated_easy", "generated_medium", "generated_hard")
seeds = st.integers(min_value=0, max_value=10**6)
difficulties = st.sampled_from(sorted(DIFFICULTIES))


def _check_structure(config):
    validate_scenario(config)
    tasks = list(config["tasks"])
    added = [e["task"] for e in config["scheduled_events"] if e["type"] == "add_task"]
    team_skills = {s for e in config["employees"] for s in e.skills}
    # The team alone covers every task (the contractor is a backup, not a requirement)
    for task in tasks:
        assert task.required_skill in team_skills
    for task in added:
        assert task["required_skill"] in team_skills
    assert team_skills <= KNOWN_SKILLS
    assert any(t.is_critical_path for t in tasks)
    # Every disruption is forecast by the risk it names, due on its day
    risks = {r.id: r for r in config["risks"]}
    for event in config["scheduled_events"]:
        assert risks[event["risk_id"]].trigger_day == event["day"]
        assert 1 <= event["day"] <= config["total_days"]
    assert config["budget_total"] > config["daily_burn_rate"] * config["total_days"]


@settings(max_examples=200, deadline=None)
@given(seed=seeds, difficulty=difficulties)
def test_generated_scenarios_are_valid(seed, difficulty):
    config = generate_scenario(seed, difficulty)
    _check_structure(config)
    assert config["seed"] == seed
    assert config["task_id"] == f"generated_{difficulty}"
    knobs = settings_for(difficulty, seed)
    assert len(config["tasks"]) == knobs.num_tasks
    assert len(config["employees"]) == knobs.num_employees
    assert len(config["scheduled_events"]) == knobs.disruptions


@settings(max_examples=100, deadline=None)
@given(seed=seeds, difficulty=difficulties)
def test_the_heuristic_plays_generated_scenarios_to_the_end(seed, difficulty):
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no "seed is ignored" warning
        outcome = run_episode(HeuristicPolicy(), f"generated_{difficulty}", scenario_seed=seed)
    total_days = generate_scenario(seed, difficulty)["total_days"]
    assert 1 <= outcome.steps <= total_days
    assert 0.0 <= outcome.final_score <= 1.0
    assert outcome.scenario_seed == seed


@pytest.mark.parametrize("difficulty", sorted(DIFFICULTIES))
@pytest.mark.parametrize("policy", [IdlePolicy, RandomPolicy])
def test_other_policies_play_generated_scenarios_to_the_end(policy, difficulty):
    for seed in range(5):
        outcome = run_episode(policy(), f"generated_{difficulty}", seed=seed, scenario_seed=seed)
        assert 0.0 <= outcome.final_score <= 1.0


@pytest.mark.parametrize("difficulty", sorted(DIFFICULTIES))
def test_the_heuristic_beats_idling_on_average(difficulty):
    task_id = f"generated_{difficulty}"
    heuristic = [run_episode(HeuristicPolicy(), task_id, scenario_seed=s) for s in range(10)]
    idle = [run_episode(IdlePolicy(), task_id, scenario_seed=s) for s in range(10)]
    assert sum(h.final_score for h in heuristic) > sum(i.final_score for i in idle)


def test_same_seed_same_scenario():
    for difficulty in DIFFICULTIES:
        assert generate_scenario_data(7, difficulty) == generate_scenario_data(7, difficulty)
        assert generate_scenario(7, difficulty) == generate_scenario(7, difficulty)


def test_different_seeds_give_different_scenarios():
    datas = [generate_scenario_data(seed) for seed in range(10)]
    distinct = {repr(d["tasks"]) + repr(d["employees"]) for d in datas}
    assert len(distinct) == 10


def _trajectory(task_id, seed):
    env = AdaptiveProjectManagerEnv()
    obs = env.reset(task_id=task_id, seed=seed)
    policy = HeuristicPolicy()
    steps = [obs.model_dump()]
    while not obs.done:
        obs = env.step(policy.act(obs))
        steps.append(obs.model_dump(exclude={"metadata"}))
    return steps


def test_reset_seed_is_honoured_without_a_warning():
    env = AdaptiveProjectManagerEnv()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        first = env.reset(task_id="generated", seed=3)
        again = env.reset(task_id="generated", seed=3)
        other = env.reset(task_id="generated", seed=4)
    assert first.tasks == again.tasks and first.employees == again.employees
    assert (first.tasks, first.employees) != (other.tasks, other.employees)


def test_same_seed_same_trajectory():
    assert _trajectory("generated_hard", 11) == _trajectory("generated_hard", 11)


def test_reset_without_a_seed_generates_scenario_zero():
    unseeded = AdaptiveProjectManagerEnv().reset(task_id="generated_easy")
    zero = AdaptiveProjectManagerEnv().reset(task_id="generated_easy", seed=0)
    assert unseeded.tasks == zero.tasks and unseeded.employees == zero.employees


def test_generated_is_the_medium_difficulty():
    assert TASK_REGISTRY["generated"](5) == TASK_REGISTRY["generated_medium"](5)
    assert TASK_REGISTRY["generated"](5) == generate_scenario(5, "medium")


def test_fixed_scenarios_still_warn_about_a_seed():
    with pytest.warns(UserWarning, match=r"reset\(seed=3\) is ignored"):
        AdaptiveProjectManagerEnv().reset(task_id="easy", seed=3)


@pytest.mark.parametrize("task_id", GENERATED_IDS)
def test_generated_scenarios_use_the_base_grader(task_id):
    assert GRADER_REGISTRY[task_id] is compute_final_score


def test_every_registered_task_has_a_grader():
    assert set(TASK_REGISTRY) <= set(GRADER_REGISTRY)


def test_settings_can_be_overridden():
    data = generate_scenario_data(
        1, "easy", num_tasks=12, num_employees=6, disruptions=3, dependency_density=0.0
    )
    assert len(data["tasks"]) == 12 and len(data["employees"]) == 6
    assert len(data["scheduled_events"]) == 3
    assert all(t["dependencies"] == [] for t in data["tasks"])
    _check_structure(generate_scenario(1, "easy", num_tasks=12, num_employees=6, disruptions=3))


def test_more_slack_gives_more_days():
    tight = generate_scenario_data(2, "medium", slack=0.0)
    loose = generate_scenario_data(2, "medium", slack=1.0)
    assert loose["total_days"] > tight["total_days"]
    assert loose["tasks"] == tight["tasks"]


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"difficulty": "nightmare"}, "Unknown difficulty"),
        ({"num_tasks": 1}, "num_tasks"),
        ({"slack": -0.5}, "slack"),
        ({"budget": 5}, "Unknown generator setting"),
        ({"seed": "7"}, "must be an integer"),
    ],
)
def test_bad_arguments_are_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        generate_scenario(**kwargs)


def test_generator_settings_check():
    with pytest.raises(ValueError, match="dependency_density"):
        GeneratorSettings(
            num_tasks=5, num_employees=3, dependency_density=2, disruptions=0, slack=0.1
        ).check()


def test_http_reset_passes_the_seed():
    from fastapi.testclient import TestClient

    from apm_env.server.app import build_app

    client = TestClient(build_app())

    def tasks(seed):
        body = {"task_id": "generated", "seed": seed}
        return client.post("/reset", json=body).json()["observation"]["tasks"]

    assert tasks(5) == tasks(5)
    assert tasks(5) != tasks(6)
