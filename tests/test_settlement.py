"""
Failure terminations are settled to the deadline before grading (follow-up to plan #48).

An episode ended early by a failure (burnout collapse, budget exhausted,
deadlock, stall) must not lock in a better score than running the clock out.
"""

import pytest

from apm_env.graders import compute_final_score
from apm_env.models import Assignment, ProjectAction, ProjectState, TaskState
from apm_env.policies import HeuristicPolicy, RandomPolicy
from apm_env.server.environment import AdaptiveProjectManagerEnv

TASK_IDS = ("easy", "medium", "hard")


class NoFailureEnv(AdaptiveProjectManagerEnv):
    """Ends episodes only when all work is resolved or on the deadline."""

    def _check_termination(self) -> None:
        ps = self._project
        if all(t.is_resolved for t in ps.tasks) or ps.day >= ps.total_days:
            self._done = True

    def stand_down(self) -> None:
        """Take everyone off their tasks: from now on nobody works."""
        for emp in self._project.employees:
            emp.assigned_task_id = None
            emp.workload = 0.0
        for task in self._project.tasks:
            task.assigned_employees = []


def _heuristic(obs):
    return HeuristicPolicy().act(obs)


def _overtime(obs):
    return HeuristicPolicy().act(obs).model_copy(update={"contingency_action": "request_overtime"})


def _grind(obs, overtime=False):
    """Every available employee on a workable task (round-robin), every day."""
    done = {t.id for t in obs.tasks if t.status == "done"}
    workable = [
        t.id
        for t in obs.tasks
        if t.status in ("todo", "in_progress") and all(d in done for d in t.dependencies)
    ]
    on_duty = [e for e in obs.employees if e.available]
    assignments = (
        [
            Assignment(employee_id=e.id, task_id=workable[i % len(workable)])
            for i, e in enumerate(on_duty)
        ]
        if workable
        else []
    )
    return ProjectAction(
        assignments=assignments,
        contingency_action="request_overtime" if overtime else "none",
    )


def _grind_with_overtime(obs):
    """Drives every scenario's team into a burnout collapse within a few days."""
    return _grind(obs, overtime=True)


def _settled_and_idle(policy, task_id):
    """
    Play ``policy`` until a failure ends the episode; also replay the same
    actions in a NoFailureEnv, stand the team down there at the failure and
    leave it idle to the deadline. Returns both final observations (or None
    when the episode didn't fail).
    """
    env, continued = AdaptiveProjectManagerEnv(), NoFailureEnv()
    obs = env.reset(task_id=task_id)
    cont = continued.reset(task_id=task_id)
    while not obs.done:
        action = policy(obs)
        obs = env.step(action)
        cont = continued.step(action)
    if obs.settlement is None:
        return None
    continued.stand_down()
    while not cont.done:
        cont = continued.step(ProjectAction())
    return obs, cont


@pytest.mark.parametrize("task_id", TASK_IDS)
@pytest.mark.parametrize("seed", range(25))
def test_a_failure_never_scores_above_idling_to_the_deadline(task_id, seed):
    """
    Deterministic construction: the same actions in an environment that
    doesn't end on failure, with the team stood down at the failure and left
    idle. Idling to the deadline costs the same running costs and the same
    satisfaction as the settlement; it only lets burnout recover, which the
    settlement doesn't credit.
    """
    policies = [RandomPolicy(seed).act]
    if seed == 0:
        policies += [_heuristic, _overtime, _grind, _grind_with_overtime]
    for policy in policies:
        outcome = _settled_and_idle(policy, task_id)
        if outcome is None:
            continue
        settled, idle = outcome
        assert settled.final_score <= idle.final_score + 1e-12


def test_permanent_overtime_does_not_beat_the_heuristic_on_hard():
    def play(policy):
        env = AdaptiveProjectManagerEnv()
        obs = env.reset(task_id="hard")
        while not obs.done:
            obs = env.step(policy(obs))
        return obs

    assert play(_overtime).final_score < play(_heuristic).final_score


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_grinding_collapses_every_team(task_id):
    _, obs, _ = _collapse(task_id)
    assert obs.settlement is not None and obs.settlement["reason"] == "burnout_collapse"


def _collapse(task_id="hard"):
    env = AdaptiveProjectManagerEnv()
    obs = env.reset(task_id=task_id)
    before = None
    while not obs.done:
        before = env.get_project_state().model_copy(deep=True)
        obs = env.step(_grind_with_overtime(obs))
    return env, obs, before


def test_the_settlement_is_reported_and_charged():
    env, obs, _ = _collapse()
    ps = env.get_project_state()
    settlement = obs.settlement
    assert settlement is not None
    assert settlement["reason"] == "burnout_collapse"
    assert settlement["days"] == ps.total_days - obs.day == ps.settled_days > 0
    assert obs.day == ps.day < ps.total_days  # the episode still ended on the failure day
    assert obs.days_remaining == ps.total_days - ps.day
    assert "Settled the" in obs.message and "remaining day(s)" in obs.message
    assert obs.metadata["settlement"] == settlement
    assert settlement["satisfaction_after"] == ps.stakeholder_satisfaction
    assert settlement["satisfaction_after"] < settlement["satisfaction_before"]


def test_each_settled_day_costs_the_current_team_without_overtime():
    env, obs, before = _collapse()
    ps = env.get_project_state()
    # Spent = up to and including the failure day + the settlement
    day_cost = env._daily_running_cost(overtime=False)
    assert obs.settlement["cost"] == pytest.approx(day_cost * obs.settlement["days"])
    assert ps.budget_spent > before.budget_spent + obs.settlement["cost"] - 1e-9


def test_burnout_is_left_as_it_is():
    env, continued = AdaptiveProjectManagerEnv(), NoFailureEnv()
    obs = env.reset(task_id="hard")
    continued.reset(task_id="hard")
    while not obs.done:
        action = _grind_with_overtime(obs)
        obs = env.step(action)
        continued.step(action)
    assert obs.settlement is not None
    # The same burnout as the same day without the failure check: no recovery
    assert [e.burnout for e in env.get_project_state().employees] == [
        e.burnout for e in continued.get_project_state().employees
    ]


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_endings_that_are_not_failures_are_not_settled(task_id):
    env = AdaptiveProjectManagerEnv()
    obs = env.reset(task_id=task_id)
    while not obs.done:
        obs = env.step(ProjectAction())  # idle: runs to the deadline
    assert obs.settlement is None and env.get_project_state().settled_days == 0
    assert "Settled" not in obs.message


def test_a_finished_project_is_not_settled():
    env = AdaptiveProjectManagerEnv()
    obs = env.reset(task_id="easy")
    while not obs.done:
        obs = env.step(_heuristic(obs))
    assert "All tasks completed" in obs.message
    assert obs.settlement is None


def test_settled_days_count_as_used_for_the_early_finish_bonus():
    task = TaskState(
        id="t",
        required_skill="api",
        original_effort=1.0,
        remaining_effort=0.0,
        status="done",
        is_critical_path=True,
    )
    early = ProjectState(day=5, total_days=10, tasks=[task])
    settled = early.model_copy(update={"settled_days": 5})
    on_time = early.model_copy(update={"day": 10})
    assert compute_final_score(early) > compute_final_score(settled)
    assert compute_final_score(settled) == pytest.approx(compute_final_score(on_time))


def test_a_new_episode_clears_the_settlement():
    env, obs, _ = _collapse()
    assert obs.settlement is not None
    obs = env.reset(task_id="hard")
    assert obs.settlement is None and env.get_project_state().settled_days == 0
