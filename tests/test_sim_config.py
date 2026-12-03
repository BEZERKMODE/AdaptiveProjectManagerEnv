"""Tests for the SimConfig tuning model and per-scenario sim_config overrides."""

import pytest

from apm_env.models import Assignment, ProjectAction
from apm_env.server.environment import AdaptiveProjectManagerEnv
from apm_env.tasks import SHIPPED_SCENARIOS, TASK_REGISTRY, get_easy_task, validate_scenario
from apm_env.tasks.sim_config import SimConfig

CONTRACTOR_SKILLS = AdaptiveProjectManagerEnv.CONTRACTOR_SKILLS
WORK_ON_TASK_2 = ProjectAction(assignments=[Assignment(employee_id="emp_2", task_id="task_2")])


def _register(monkeypatch, sim_config):
    """Register an easy-scenario copy with the given sim_config as "tuned"."""

    def tuned():
        config = get_easy_task()
        config["sim_config"] = sim_config
        return config

    monkeypatch.setitem(TASK_REGISTRY, "tuned", tuned)


def test_every_field_has_a_class_constant_with_its_default():
    defaults = SimConfig()
    for field in SimConfig.model_fields:
        name = SimConfig.constant_name(field)
        assert name in vars(AdaptiveProjectManagerEnv), name
        assert getattr(AdaptiveProjectManagerEnv, name) == getattr(defaults, field), name


def test_defaults_are_the_benchmark_values():
    # Spot-check a few against the values the benchmark was tuned with
    config = SimConfig()
    assert config.burnout_work_rate == 0.15
    assert config.reward_normalize_factor == 40.0
    assert (config.tech_debt_min_delay, config.tech_debt_max_delay) == (2, 4)
    assert config.max_reprioritizations == 3


# Shipped scenarios that turn technical debt on (the medium and hard tiers)
TECHNICAL_DEBT_SCENARIOS = {
    "medium",
    "hard",
    "mobile_app_launch",
    "data_platform_migration",
    "security_incident_response",
}


@pytest.mark.parametrize("task_id", ["easy", "medium", "hard"])
def test_shipped_scenarios_use_the_defaults(make_env, task_id):
    # Apart from turning technical debt on, the original scenarios tune nothing
    env = make_env(task_id)
    assert env.sim_config == SimConfig(technical_debt=task_id in TECHNICAL_DEBT_SCENARIOS)


@pytest.mark.parametrize("task_id", SHIPPED_SCENARIOS)
def test_technical_debt_is_on_in_the_medium_and_hard_tier_scenarios(make_env, task_id):
    assert make_env(task_id).TECHNICAL_DEBT is (task_id in TECHNICAL_DEBT_SCENARIOS)


def test_scenario_override_applies_to_its_episode(monkeypatch):
    _register(monkeypatch, {"burnout_work_rate": 0.3})
    env = AdaptiveProjectManagerEnv()
    env.reset(task_id="tuned")

    assert env.BURNOUT_WORK_RATE == 0.3
    assert env.sim_config.burnout_work_rate == 0.3
    assert AdaptiveProjectManagerEnv.BURNOUT_WORK_RATE == 0.15  # class untouched

    env.step(WORK_ON_TASK_2)
    bob = env._employees_by_id()["emp_2"]
    assert bob.burnout == pytest.approx(0.3)


def test_override_ends_with_the_scenario(monkeypatch):
    _register(monkeypatch, {"burnout_work_rate": 0.3})
    env = AdaptiveProjectManagerEnv()
    env.reset(task_id="tuned")
    env.reset(task_id="easy")

    assert env.BURNOUT_WORK_RATE == AdaptiveProjectManagerEnv.BURNOUT_WORK_RATE
    env.step(WORK_ON_TASK_2)
    assert env._employees_by_id()["emp_2"].burnout == pytest.approx(0.15)


def test_class_constant_change_still_applies_after_reset(monkeypatch, easy_env):
    monkeypatch.setattr(AdaptiveProjectManagerEnv, "BURNOUT_WORK_RATE", 0.05)

    easy_env.step(WORK_ON_TASK_2)

    assert easy_env._employees_by_id()["emp_2"].burnout == pytest.approx(0.05)


def test_empty_or_missing_sim_config_keeps_the_defaults(monkeypatch):
    for sim_config in (None, {}):
        _register(monkeypatch, sim_config)
        env = AdaptiveProjectManagerEnv()
        env.reset(task_id="tuned")
        assert env.sim_config == SimConfig()


@pytest.mark.parametrize(
    "sim_config, expected",
    [
        ({"burnout_rate": 0.1}, "sim_config.burnout_rate: Extra inputs are not permitted"),
        ({"burnout_work_rate": -0.1}, "sim_config.burnout_work_rate: Input should be greater"),
        ({"burnout_work_rate": "fast"}, "sim_config.burnout_work_rate: Input should be a valid"),
        ({"max_reprioritizations": 1.5}, "sim_config.max_reprioritizations: Input should be"),
        ({"ramp_up_penalty": 2.0}, "sim_config.ramp_up_penalty: Input should be less"),
        ({"tech_debt_min_delay": 5}, "tech_debt_min_delay must not exceed tech_debt_max_delay"),
        (
            {"effort_uncertainty_min": 2.0},
            "effort_uncertainty_min must not exceed effort_uncertainty_max",
        ),
        (["burnout_work_rate"], "sim_config: Input should be a valid dictionary"),
    ],
)
def test_invalid_sim_config_is_rejected(sim_config, expected):
    config = get_easy_task()
    config["sim_config"] = sim_config
    with pytest.raises(ValueError) as exc_info:
        validate_scenario(config, contractor_skills=CONTRACTOR_SKILLS)
    assert expected in str(exc_info.value)


def test_reset_rejects_invalid_sim_config(monkeypatch):
    _register(monkeypatch, {"burnout_work_rate": -1})
    with pytest.raises(ValueError, match="sim_config.burnout_work_rate"):
        AdaptiveProjectManagerEnv().reset(task_id="tuned")


def test_ints_are_accepted_for_float_fields():
    assert SimConfig.overrides({"reward_normalize_factor": 20}) == {"reward_normalize_factor": 20.0}
