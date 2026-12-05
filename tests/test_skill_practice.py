"""
Skills improve with practice (plan #98): with the skill_practice sim_config
option, each day of work on a task raises the worker's proficiency level in
its required skill by skill_practice_rate, up to skill_practice_cap.
"""

from typing import Any, Dict, Optional

import pytest

import inference
from apm_env.models import Assignment, ProjectAction
from apm_env.policies import HeuristicPolicy
from apm_env.server.environment import AdaptiveProjectManagerEnv
from apm_env.tasks import TASK_REGISTRY, get_easy_task, validate_scenario

BOB_ON_TASK_2 = ProjectAction(assignments=[Assignment(employee_id="emp_2", task_id="task_2")])
PRACTICE = {"skill_practice": True, "skill_practice_rate": 0.1}


def _register(
    monkeypatch,
    sim_config: Optional[Dict[str, Any]],
    levels: Dict[str, Dict[str, float]],
    base: str = "easy",
) -> None:
    make = TASK_REGISTRY[base]

    def scenario() -> Dict[str, Any]:
        config = make()
        if sim_config is not None:
            config["sim_config"] = dict(sim_config)
        for emp in config["employees"]:
            emp.skill_levels = dict(levels.get(emp.id, {}))
        return config

    monkeypatch.setitem(TASK_REGISTRY, base, scenario)


def _env(base: str = "easy") -> AdaptiveProjectManagerEnv:
    env = AdaptiveProjectManagerEnv()
    env.reset(task_id=base)
    return env


def _level(env: AdaptiveProjectManagerEnv, emp_id: str, skill: str) -> float:
    return env._employees_by_id()[emp_id].skill_levels[skill]


def test_off_by_default(env):
    assert env.SKILL_PRACTICE is False


def test_levels_do_not_change_when_off(monkeypatch):
    _register(monkeypatch, None, {"emp_2": {"backend": 0.5}})
    env = _env()
    for _ in range(3):
        env.step(BOB_ON_TASK_2)
    assert _level(env, "emp_2", "backend") == 0.5


def test_each_day_of_work_raises_the_level(monkeypatch):
    _register(monkeypatch, PRACTICE, {"emp_2": {"backend": 0.5, "database": 0.5}})
    env = _env()
    env.step(BOB_ON_TASK_2)
    assert _level(env, "emp_2", "backend") == pytest.approx(0.6)
    env.step(ProjectAction())
    assert _level(env, "emp_2", "backend") == pytest.approx(0.7)
    assert _level(env, "emp_2", "database") == 0.5  # only the task's skill


def test_the_gain_counts_from_the_next_day(monkeypatch):
    _register(monkeypatch, PRACTICE, {"emp_2": {"backend": 0.5}})
    env = _env()
    env.step(BOB_ON_TASK_2)  # worked at 0.5 x ramp-up, then 0.5 -> 0.6
    task = env._tasks_by_id()["task_2"]
    before = task.remaining_effort
    env.step(ProjectAction())  # works at 0.6, then 0.6 -> 0.7
    assert before - task.remaining_effort == pytest.approx(0.6)


def test_levels_stop_at_the_cap(monkeypatch):
    _register(
        monkeypatch,
        {**PRACTICE, "skill_practice_cap": 0.75},
        {"emp_2": {"backend": 0.5}, "emp_1": {"ui_design": 0.9}},
    )
    env = _env()
    action = ProjectAction(
        assignments=[
            Assignment(employee_id="emp_2", task_id="task_2"),
            Assignment(employee_id="emp_1", task_id="task_1"),
        ]
    )
    for _ in range(4):
        env.step(action)
    assert _level(env, "emp_2", "backend") == pytest.approx(0.75)
    assert _level(env, "emp_1", "ui_design") == 0.9  # above the cap already: left alone


def test_no_practice_without_work(monkeypatch):
    # Idle, resting and related-skill work train nothing
    _register(monkeypatch, PRACTICE, {"emp_2": {"backend": 0.5}, "emp_3": {"frontend": 0.5}})
    env = _env()
    env.step(ProjectAction())  # everyone idle
    env.step(ProjectAction(rest=["emp_2"]))
    assert _level(env, "emp_2", "backend") == 0.5

    env.step(BOB_ON_TASK_2)
    env.step(ProjectAction(rest=["emp_2"]))  # assigned but off today
    assert _level(env, "emp_2", "backend") == pytest.approx(0.6)


def test_employees_without_levels_are_unaffected(monkeypatch):
    # The shipped scenarios have no levels, so turning practice on changes nothing
    baseline = _play("medium")
    _register(monkeypatch, PRACTICE, {}, base="medium")
    practiced = _play("medium")
    assert practiced == baseline


def _play(task_id: str):
    policy = HeuristicPolicy()
    env = AdaptiveProjectManagerEnv()
    obs = env.reset(task_id=task_id)
    trajectory = [obs.model_dump(exclude={"metadata"})]
    while not obs.done:
        obs = env.step(policy.act(obs))
        trajectory.append(obs.model_dump(exclude={"metadata"}))
    return trajectory


def test_practice_is_deterministic(monkeypatch):
    _register(monkeypatch, PRACTICE, {"emp_2": {"backend": 0.3}, "emp_3": {"testing": 0.4}})
    assert _play("easy") == _play("easy")


def test_the_scenario_config_is_not_changed_by_practice(monkeypatch):
    _register(monkeypatch, PRACTICE, {"emp_2": {"backend": 0.5}})
    env = _env()
    env.step(BOB_ON_TASK_2)
    env.reset(task_id="easy")
    assert _level(env, "emp_2", "backend") == 0.5


# --- Exploit check: practice pays nothing by itself ---------------------------------


def test_practice_earns_no_reward(monkeypatch):
    _register(monkeypatch, None, {"emp_2": {"backend": 0.5}})
    plain = _env().step(BOB_ON_TASK_2)
    _register(monkeypatch, PRACTICE, {"emp_2": {"backend": 0.5}})
    practiced = _env().step(BOB_ON_TASK_2)
    assert practiced.reward_breakdown == plain.reward_breakdown


# --- Configuration and prompt --------------------------------------------------------


@pytest.mark.parametrize(
    "sim_config, expected",
    [
        ({"skill_practice": "on"}, "sim_config.skill_practice"),
        ({"skill_practice_rate": -0.1}, "sim_config.skill_practice_rate"),
        ({"skill_practice_cap": 1.5}, "sim_config.skill_practice_cap"),
    ],
)
def test_invalid_practice_config_is_rejected(sim_config, expected):
    config = get_easy_task()
    config["sim_config"] = sim_config
    with pytest.raises(ValueError, match=expected):
        validate_scenario(config, contractor_skills=AdaptiveProjectManagerEnv.CONTRACTOR_SKILLS)


def test_the_prompt_describes_practice_only_when_enabled():
    class Practice(AdaptiveProjectManagerEnv):
        SKILL_PRACTICE = True

    assert "PRACTICE" not in inference.SYSTEM_PROMPT
    assert "rises by 0.02 (up to 1), from the next day on" in inference.build_system_prompt(
        Practice
    )
