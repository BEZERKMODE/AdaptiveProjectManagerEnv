"""
Quality score and bugs found after release (plan #102).

With the quality_tracking sim_config option each day of work has a quality
(skill match, tired workers, overtime, pair review), a done task keeps the
work-weighted average, and at release (the episode's end) low-quality tasks
can escape bugs. The quality score (the share of the delivered effort that
shipped clean) then takes QUALITY_WEIGHT of the final score. Off, nothing
changes.
"""

from typing import Any, Dict, Optional

import pytest

import inference
from apm_env.graders import GRADER_REGISTRY, compute_final_score
from apm_env.graders.base_grader import QUALITY_WEIGHT
from apm_env.models import Assignment, ProjectAction, TaskState
from apm_env.policies import HeuristicPolicy
from apm_env.server.engine.base import stream_rng
from apm_env.server.environment import AdaptiveProjectManagerEnv
from apm_env.tasks import TASK_REGISTRY, get_easy_task, validate_scenario

ON = {"quality_tracking": True}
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


def _play(env: AdaptiveProjectManagerEnv):
    policy = HeuristicPolicy()
    obs = env._create_observation()
    while not obs.done:
        obs = env.step(policy.act(obs))
    return obs


def _assign(*pairs: str) -> ProjectAction:
    return ProjectAction(
        assignments=[Assignment(employee_id=e, task_id=t) for e, t in zip(pairs[::2], pairs[1::2])]
    )


# --- Off by default ------------------------------------------------------------------


def test_off_by_default(env):
    assert env.QUALITY_TRACKING is False
    obs = _play(env)
    assert obs.quality is None
    assert all(t.quality is None for t in obs.tasks)
    state = env.get_project_state()
    assert state.quality_score is None and state.escaped_bugs == []


# --- Daily quality --------------------------------------------------------------------


def _day_quality(env: AdaptiveProjectManagerEnv, task_id: str) -> float:
    return env._day_quality(env._tasks_by_id()[task_id], env._employees_by_id())


def test_an_exact_match_works_at_full_quality(monkeypatch):
    _register(monkeypatch, ON)
    env = _env()
    env.step(_assign("emp_2", "task_2"))
    assert _day_quality(env, "task_2") == 1.0


def test_no_matching_skill_works_at_zero_quality(monkeypatch):
    _register(monkeypatch, ON)
    env = _env()
    task = env._tasks_by_id()["task_2"]  # backend
    task.assigned_employees = ["emp_1"]  # Alice: no backend, no related skill
    assert env._day_quality(task, env._employees_by_id()) == 0.0


def test_overtime_and_burnout_lower_quality_and_review_restores_some(monkeypatch):
    _register(
        monkeypatch,
        {
            **ON,
            "quality_overtime_factor": 0.8,
            "quality_burnout_factor": 0.5,
            "quality_pair_bonus": 0.5,
        },
    )
    env = _env()
    employees = env._employees_by_id()
    task = env._tasks_by_id()["task_3"]  # frontend: Alice and Carol both exact
    task.assigned_employees = ["emp_1"]
    env._project.overtime_active = True
    assert env._day_quality(task, employees) == pytest.approx(0.8)

    env._project.overtime_active = False
    employees["emp_1"].burnout = 0.85  # above the 0.8 productivity threshold
    assert env._day_quality(task, employees) == pytest.approx(0.5)

    task.assigned_employees = ["emp_1", "emp_3"]  # tired Alice + fresh Carol, reviewed
    mean = (0.5 + 1.0) / 2
    assert env._day_quality(task, employees) == pytest.approx(mean + (1 - mean) * 0.5)


def test_a_tasks_quality_is_the_work_weighted_average(monkeypatch):
    _register(monkeypatch, {**ON, "quality_overtime_factor": 0.5})
    env = _env()
    env.step(_assign("emp_2", "task_2"))  # day 1: ramp-up, 0.5 work at 1.0
    env.step(ProjectAction(contingency_action="request_overtime"))  # 1.2 work at 0.5
    weighted, work = env._quality_work["task_2"]
    assert work == pytest.approx(0.5 + 1.2)
    assert weighted == pytest.approx(0.5 * 1.0 + 1.2 * 0.5)
    while env._tasks_by_id()["task_2"].status != "done":
        env.step(ProjectAction())
    weighted, work = env._quality_work["task_2"]
    assert env._tasks_by_id()["task_2"].quality == pytest.approx(weighted / work)
    assert env._tasks_by_id()["task_2"].quality < 1.0


# --- Release -------------------------------------------------------------------------


def _released(env: AdaptiveProjectManagerEnv, qualities: Dict[str, float]):
    for task in env._project.tasks:
        if task.id in qualities:
            task.status, task.quality = "done", qualities[task.id]
    env._release()
    return env.get_project_state()


def test_perfect_work_never_escapes_a_bug(monkeypatch):
    _register(monkeypatch, ON)
    state = _released(_env(), {"task_1": 1.0, "task_2": 1.0})
    assert state.escaped_bugs == [] and state.quality_score == 1.0


def test_zero_quality_always_escapes_a_bug(monkeypatch):
    _register(monkeypatch, ON)
    state = _released(_env(), {"task_1": 0.0, "task_2": 1.0})
    assert state.escaped_bugs == ["task_1"]
    # task_1 is 2 of the 5 delivered person-days
    assert state.quality_score == pytest.approx(3 / 5)


def test_each_tasks_draw_is_its_own_and_monotone(monkeypatch):
    _register(monkeypatch, ON)
    seed = get_easy_task()["seed"]
    draw = stream_rng(seed, "escaped_bug:task_1").random()
    for quality in (0.0, 0.2, 0.5, 0.8, 1.0):
        state = _released(_env(), {"task_1": quality})
        assert ("task_1" in state.escaped_bugs) == (draw < 1 - quality)
        # Other tasks' outcomes don't change which way task_1's goes
        state = _released(_env(), {"task_1": quality, "task_2": 0.0, "task_3": 0.5})
        assert ("task_1" in state.escaped_bugs) == (draw < 1 - quality)


def test_nothing_delivered_scores_no_quality(monkeypatch):
    _register(monkeypatch, ON)
    state = _released(_env(), {})
    assert state.quality_score == 0.0


def test_the_bug_rate_scales_the_chance(monkeypatch):
    _register(monkeypatch, {**ON, "quality_bug_rate": 0.0})
    state = _released(_env(), {"task_1": 0.0})
    assert state.escaped_bugs == [] and state.quality_score == 1.0


# --- Episode and score ------------------------------------------------------------------


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_the_final_observation_reports_quality_and_the_score_includes_it(monkeypatch, task_id):
    _register(monkeypatch, ON, base=task_id)
    env = _env(task_id)
    obs = env._create_observation()
    assert obs.quality == {"work_quality": None}
    obs = _play(env)
    state = env.get_project_state()

    assert state.quality_score is not None
    assert obs.quality is not None
    assert obs.quality["quality_score"] == state.quality_score
    assert obs.quality["escaped_bugs"] == state.escaped_bugs
    assert obs.quality["quality_weight"] == QUALITY_WEIGHT
    assert obs.quality["work_quality"] == pytest.approx(env._work_quality())
    assert "Release:" in obs.message
    done = [t for t in obs.tasks if t.status == "done"]
    assert done and all(t.quality is not None for t in done)

    # The grader's rule: the usual score with QUALITY_WEIGHT given to quality
    without = state.model_copy(update={"quality_score": None})
    usual = compute_final_score(without)
    assert compute_final_score(state) == pytest.approx(
        (1 - QUALITY_WEIGHT) * usual + QUALITY_WEIGHT * state.quality_score
    )
    assert obs.final_score == pytest.approx(GRADER_REGISTRY[task_id](state))
    # ... and the terminal reward follows it
    terminal = obs.reward_breakdown["terminal_score"]
    assert terminal == pytest.approx(env.REWARD_TERMINAL_SCORE * obs.final_score)


def test_release_happens_once(monkeypatch):
    _register(monkeypatch, ON)
    env = _env()
    obs = _play(env)
    again = env.step(ProjectAction())
    assert again.final_score == obs.final_score
    assert again.quality == obs.quality


def test_doing_nothing_scores_lower_with_quality_on(monkeypatch):
    def idle_score() -> float:
        env = _env()
        obs = env._create_observation()
        while not obs.done:
            obs = env.step(ProjectAction())
        assert obs.final_score is not None
        return obs.final_score

    off = idle_score()
    _register(monkeypatch, ON)
    assert idle_score() == pytest.approx((1 - QUALITY_WEIGHT) * off)


def test_permanent_overtime_lowers_quality(monkeypatch):
    _register(monkeypatch, ON, base="medium")
    plain = _play(_env("medium"))
    env = _env("medium")
    policy = HeuristicPolicy()
    obs = env._create_observation()
    while not obs.done:
        action = policy.act(obs).model_copy(update={"contingency_action": "request_overtime"})
        obs = env.step(action)
    assert plain.quality is not None and obs.quality is not None
    assert obs.quality["work_quality"] < plain.quality["work_quality"]


# --- Validation, prompt -----------------------------------------------------------------


@pytest.mark.parametrize(
    "field", ["quality_overtime_factor", "quality_burnout_factor", "quality_pair_bonus"]
)
def test_validation_checks_the_factors(field):
    config = get_easy_task()
    config["sim_config"] = {"quality_tracking": True, field: 1.5}
    with pytest.raises(ValueError, match=field):
        validate_scenario(config)


def test_described_only_when_on():
    class Quality(AdaptiveProjectManagerEnv):
        QUALITY_TRACKING = True

    assert "QUALITY:" not in inference.SYSTEM_PROMPT
    prompt = inference.build_system_prompt(Quality)
    assert "11. QUALITY: each day's work on a task has a quality" in prompt
    assert "The final score is 0.9 x the score above + 0.1 x the quality score." in prompt


def test_the_user_prompt_shows_a_done_tasks_quality():
    task = TaskState(id="t", name="T", required_skill="qa", original_effort=1, remaining_effort=0)
    task.status, task.quality = "done", 0.75
    prompt = inference.build_user_prompt(
        day=1,
        days_remaining=1,
        budget_remaining=1.0,
        project_completion=1.0,
        average_burnout=0.0,
        tasks=[task],
        employees=[],
        message="",
    )
    assert "| quality=0.75" in prompt


# --- Exploits with the option on ----------------------------------------------------------


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_no_exploit_policy_beats_the_heuristic_with_quality_on(monkeypatch, task_id):
    from tests.test_exploit_policies import EXPLOITS

    _register(monkeypatch, ON, base=task_id)
    heuristic = _play(_env(task_id)).final_score
    assert heuristic is not None
    for exploit in EXPLOITS:
        policy = exploit()
        env = _env(task_id)
        obs = env._create_observation()
        while not obs.done:
            obs = env.step(policy.act(obs))
        assert obs.final_score is not None
        if exploit.layered:
            assert obs.final_score <= heuristic + 1e-9, exploit.name
        else:
            assert obs.final_score < heuristic, exploit.name
