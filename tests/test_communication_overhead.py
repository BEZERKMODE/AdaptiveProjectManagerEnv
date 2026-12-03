"""
Communication overhead that grows with team size (plan #100).

With the communication_overhead sim_config option (default 0, off), all work
each day is multiplied by 1 / (1 + rate x n(n-1)/2), where n is the number of
people working that day: a team-wide cost on top of the per-task
coordination factor.
"""

from typing import Any, Dict, List, Optional

import pytest

import inference
from apm_env.models import Assignment, ProjectAction
from apm_env.policies import HeuristicPolicy
from apm_env.server.environment import AdaptiveProjectManagerEnv
from apm_env.tasks import TASK_REGISTRY, get_easy_task, validate_scenario

RATE = 0.1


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


def _work_done(env: AdaptiveProjectManagerEnv, action: ProjectAction) -> Dict[str, float]:
    """Effort removed from each task by one step."""
    before = {t.id: t.remaining_effort for t in env.get_project_state().tasks}
    env.step(action)
    return {
        t.id: before[t.id] - t.remaining_effort
        for t in env.get_project_state().tasks
        if t.id in before
    }


def _first_day_assignments(env: AdaptiveProjectManagerEnv) -> List[Assignment]:
    return HeuristicPolicy().act(env._create_observation()).assignments


def test_off_by_default(env):
    assert env.COMMUNICATION_OVERHEAD == 0.0
    assert env._communication_factor() == 1.0


def test_the_factor_follows_the_number_of_channels(monkeypatch):
    _register(monkeypatch, {"communication_overhead": RATE})
    env = _env()
    assert env._communication_factor() == 1.0  # nobody works yet
    env.step(ProjectAction(assignments=_first_day_assignments(env)))
    n = env._working_today()
    assert n >= 2
    assert env._communication_factor() == pytest.approx(1 / (1 + RATE * n * (n - 1) / 2))


def test_all_work_is_scaled_by_the_factor(monkeypatch):
    # Day 2 (day 1 reveals each started task's true effort)
    plain = _env()
    assignments = _first_day_assignments(plain)
    plain.step(ProjectAction(assignments=assignments))
    expected = _work_done(plain, ProjectAction())
    n = plain._working_today()

    _register(monkeypatch, {"communication_overhead": RATE})
    env = _env()
    env.step(ProjectAction(assignments=assignments))
    done = _work_done(env, ProjectAction())
    factor = 1 / (1 + RATE * n * (n - 1) / 2)
    assert any(value > 0 for value in expected.values())
    for task_id, effort in expected.items():
        assert done[task_id] == pytest.approx(effort * factor)


def test_a_single_worker_pays_no_overhead(monkeypatch):
    _register(monkeypatch, {"communication_overhead": RATE})
    env = _env()
    bob = ProjectAction(assignments=[Assignment(employee_id="emp_2", task_id="task_2")])
    env.step(bob)
    done = _work_done(env, ProjectAction())  # day 2, past the ramp-up
    assert done["task_2"] == pytest.approx(1.0)


def test_only_available_people_on_a_task_in_progress_count(monkeypatch):
    _register(monkeypatch, {"communication_overhead": RATE})
    env = _env()
    env.step(ProjectAction(assignments=_first_day_assignments(env)))
    working = [e for e in env.get_project_state().employees if e.assigned_task_id]
    assert env._working_today() == len(working) >= 2

    working[0].available = False  # absent, or resting today
    assert env._working_today() == len(working) - 1
    working[1].assigned_task_id = None  # idle
    assert env._working_today() == len(working) - 2


def test_a_day_off_lowers_the_overhead_for_the_others(monkeypatch):
    _register(monkeypatch, {"communication_overhead": RATE})
    env = _env()
    env.step(ProjectAction(assignments=_first_day_assignments(env)))
    n = env._working_today()
    rested = next(e for e in env.get_project_state().employees if e.assigned_task_id)
    others = {
        e.assigned_task_id
        for e in env.get_project_state().employees
        if e.assigned_task_id and e.id != rested.id
    }
    task_id = next(iter(others - {rested.assigned_task_id}))
    without_rest = _env()
    without_rest.step(ProjectAction(assignments=_first_day_assignments(without_rest)))
    full_team = _work_done(without_rest, ProjectAction())[task_id]
    one_off = _work_done(env, ProjectAction(rest=[rested.id]))[task_id]
    assert one_off / full_team == pytest.approx(
        (1 + RATE * n * (n - 1) / 2) / (1 + RATE * (n - 1) * (n - 2) / 2)
    )


def test_overhead_lowers_the_heuristics_score(monkeypatch):
    def play(task_id: str) -> float:
        env = _env(task_id)
        policy = HeuristicPolicy()
        obs = env._create_observation()
        while not obs.done:
            obs = env.step(policy.act(obs))
        assert obs.final_score is not None
        return obs.final_score

    baseline = play("medium")
    _register(monkeypatch, {"communication_overhead": 0.05}, base="medium")
    assert play("medium") < baseline


def test_validation_rejects_a_negative_rate():
    config = get_easy_task()
    config["sim_config"] = {"communication_overhead": -0.1}
    with pytest.raises(ValueError, match="communication_overhead"):
        validate_scenario(config)


def test_described_in_the_prompt_only_when_on():
    class Overhead(AdaptiveProjectManagerEnv):
        COMMUNICATION_OVERHEAD = RATE

    assert "COMMUNICATION OVERHEAD" not in inference.SYSTEM_PROMPT
    prompt = inference.build_system_prompt(Overhead)
    assert "11. COMMUNICATION OVERHEAD: on top of the coordination tax" in prompt
    assert "1 / (1 + 0.1 x n(n-1)/2)" in prompt
    assert "77% with 3" in prompt  # 1 / (1 + 0.1 x 3)
