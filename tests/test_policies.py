"""Tests for the rule-based policies in apm_env.policies (plan #84)."""

import pytest

import inference
from apm_env.models import EmployeeState, ProjectAction, ProjectObservation, TaskState
from apm_env.policies import (
    POLICY_REGISTRY,
    HeuristicPolicy,
    IdlePolicy,
    Policy,
    RandomPolicy,
    make_policy,
    run_episode,
)
from apm_env.server.environment import AdaptiveProjectManagerEnv

TASK_IDS = ("easy", "medium", "hard")


def _play(policy: Policy, task_id: str, seed=None):
    """Run one episode; return the actions taken and the final observation."""
    env = AdaptiveProjectManagerEnv()
    obs = env.reset(task_id=task_id)
    policy.reset(seed)
    actions = []
    while not obs.done:
        action = policy.act(obs)
        actions.append(action)
        obs = env.step(action)
    return actions, obs


def _observation(tasks, employees, day=1, days_remaining=10) -> ProjectObservation:
    return ProjectObservation(
        tasks=tasks, employees=employees, day=day, days_remaining=days_remaining
    )


def _task(task_id="task_1", skill="api", **kwargs) -> TaskState:
    return TaskState(
        id=task_id, required_skill=skill, original_effort=3.0, remaining_effort=3.0, **kwargs
    )


# ---------------------------------------------------------------------------
# The common interface
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(POLICY_REGISTRY))
@pytest.mark.parametrize("task_id", TASK_IDS)
def test_every_policy_plays_every_scenario_to_the_end(name, task_id):
    policy = make_policy(name)
    assert isinstance(policy, Policy)
    assert policy.name == name
    actions, final = _play(policy, task_id)
    assert actions and all(isinstance(a, ProjectAction) for a in actions)
    assert final.done and 0.0 <= final.final_score <= 1.0


@pytest.mark.parametrize("name", sorted(POLICY_REGISTRY))
def test_every_policy_is_reproducible(name):
    first, _ = _play(make_policy(name), "medium", seed=3)
    second, _ = _play(make_policy(name), "medium", seed=3)
    assert first == second


def test_make_policy_rejects_unknown_names():
    with pytest.raises(ValueError, match="unknown policy 'greedy'.*heuristic"):
        make_policy("greedy")


# ---------------------------------------------------------------------------
# HeuristicPolicy
# ---------------------------------------------------------------------------


def test_heuristic_scores_are_pinned():
    # Same numbers as the golden trajectories (tests/golden/), recorded from this policy.
    scores = {t: _play(HeuristicPolicy(), t)[1].final_score for t in TASK_IDS}
    assert scores == pytest.approx({"easy": 0.8710, "medium": 0.4344, "hard": 0.2392}, abs=1e-4)


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_inference_get_heuristic_action_is_the_policy(task_id):
    env = AdaptiveProjectManagerEnv()
    obs = env.reset(task_id=task_id)
    policy = HeuristicPolicy()
    while not obs.done:
        action = policy.act(obs)
        assert action == inference.get_heuristic_action(
            tasks=obs.tasks,
            employees=obs.employees,
            day=obs.day,
            days_remaining=obs.days_remaining,
            average_burnout=obs.average_burnout,
        )
        obs = env.step(action)


def test_heuristic_prefers_a_related_skill_to_none():
    # backend is related to api (tasks/skills.py), qa is not; the related
    # match wins even though the qa engineer is fresher.
    obs = _observation(
        [_task(skill="api")],
        [
            EmployeeState(id="emp_qa", skills=["qa"], burnout=0.0),
            EmployeeState(id="emp_backend", skills=["backend"], burnout=0.5),
        ],
    )
    (assignment,) = HeuristicPolicy().act(obs).assignments
    assert assignment.employee_id == "emp_backend"


def test_heuristic_prefers_the_exact_skill_to_a_related_one():
    obs = _observation(
        [_task(skill="api")],
        [
            EmployeeState(id="emp_backend", skills=["backend"], burnout=0.0),
            EmployeeState(id="emp_api", skills=["api"], burnout=0.5),
        ],
    )
    (assignment,) = HeuristicPolicy().act(obs).assignments
    assert assignment.employee_id == "emp_api"


def test_heuristic_ignores_substring_skill_names():
    # The old scoring gave partial credit when a skill name was a substring
    # of the required one ("end" in "backend"); skill_match does not.
    obs = _observation(
        [_task(skill="backend")],
        [
            EmployeeState(id="emp_end", skills=["end"], burnout=0.0),
            EmployeeState(id="emp_api", skills=["api"], burnout=0.5),
        ],
    )
    (assignment,) = HeuristicPolicy().act(obs).assignments
    assert assignment.employee_id == "emp_api"


def test_heuristic_skips_unavailable_employees_and_unworkable_tasks():
    obs = _observation(
        [
            _task("task_done", status="done"),
            _task("task_blocked", status="blocked"),
            _task("task_waiting", dependencies=["task_open"]),
            _task("task_open"),
        ],
        [
            EmployeeState(id="emp_away", skills=["api"], available=False),
            EmployeeState(id="emp_1", skills=["api"]),
        ],
    )
    action = HeuristicPolicy().act(obs)
    assert [(a.employee_id, a.task_id) for a in action.assignments] == [("emp_1", "task_open")]


# ---------------------------------------------------------------------------
# RandomPolicy
# ---------------------------------------------------------------------------


def test_random_policy_depends_on_the_seed():
    seeds = {
        seed: tuple(a.model_dump_json() for a in _play(RandomPolicy(seed), "hard")[0])
        for seed in range(5)
    }
    assert len(set(seeds.values())) == 5


def test_random_policy_reset_reseeds():
    policy = RandomPolicy(seed=7)
    by_constructor, _ = _play(policy, "easy")
    again, _ = _play(policy, "easy")  # reset() with no seed reuses the constructor's
    by_reset, _ = _play(RandomPolicy(seed=0), "easy", seed=7)
    assert by_constructor == again == by_reset


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_random_policy_only_assigns_available_employees_to_workable_tasks(task_id):
    env = AdaptiveProjectManagerEnv()
    obs = env.reset(task_id=task_id)
    policy = RandomPolicy(seed=1)
    while not obs.done:
        action = policy.act(obs)
        done = {t.id for t in obs.tasks if t.status == "done"}
        workable = {
            t.id
            for t in obs.tasks
            if t.status in ("todo", "in_progress") and all(d in done for d in t.dependencies)
        }
        available = {e.id for e in obs.employees if e.available}
        for a in action.assignments:
            assert a.employee_id in available and a.task_id in workable
        obs = env.step(action)


# ---------------------------------------------------------------------------
# IdlePolicy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_idle_policy_never_acts(task_id):
    actions, _ = _play(IdlePolicy(), task_id)
    assert all(a == ProjectAction() for a in actions)


# ---------------------------------------------------------------------------
# run_episode
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_run_episode_matches_a_manual_rollout(task_id):
    outcome = run_episode(RandomPolicy(), task_id, seed=4)
    actions, final = _play(RandomPolicy(), task_id, seed=4)
    assert outcome.policy == "random" and outcome.task_id == task_id and outcome.seed == 4
    assert outcome.final_score == final.final_score
    assert outcome.steps == len(actions)
    assert outcome.scoring_version == final.scoring_version


def test_only_the_random_policy_is_stochastic():
    stochastic = {name for name, make in POLICY_REGISTRY.items() if not make().deterministic}
    assert stochastic == {"random"}
