"""Tests for the hard scenario's task graph and its grader."""

import pytest

from apm_env.graders import grade_hard
from apm_env.graders.base_grader import compute_final_score
from apm_env.graders.hard_grader import BURNOUT_PENALTY_THRESHOLD
from apm_env.models import Assignment, EmployeeState, ProjectAction, ProjectState, TaskState
from apm_env.server.environment import AdaptiveProjectManagerEnv
from apm_env.tasks import get_hard_task

BUILD_AUTH = "task_8"
BUY_AUTH = "task_15"
COMPLIANCE_AUDIT = "task_17"


def _task(env, task_id):
    return next(t for t in env.get_project_state().tasks if t.id == task_id)


def _advance_to_day(env, day):
    while env.get_project_state().day < day:
        env.step(ProjectAction())


def test_hard_task_ids_unique_including_added_tasks():
    config = get_hard_task()
    ids = [t.id for t in config["tasks"]]
    ids += [e["task"]["id"] for e in config["scheduled_events"] if e["type"] == "add_task"]
    assert len(ids) == len(set(ids))


def test_compliance_audit_is_task_17(hard_env):
    _advance_to_day(hard_env, 9)
    audit = _task(hard_env, COMPLIANCE_AUDIT)
    assert audit.name == "Compliance Audit"
    assert _task(hard_env, BUY_AUTH).name == "Buy Auth API (Vendor)"


def test_compliance_bonus_targets_the_audit_not_the_auth_purchase(hard_env):
    _advance_to_day(hard_env, 9)
    state = hard_env.get_project_state()
    hotfix_penalty = -0.08  # task_16 (production hotfix) is not done

    _task(hard_env, BUY_AUTH).status = "done"
    assert grade_hard(state) == pytest.approx(compute_final_score(state) + hotfix_penalty)

    _task(hard_env, COMPLIANCE_AUDIT).status = "done"
    assert grade_hard(state) == pytest.approx(compute_final_score(state) + hotfix_penalty + 0.03)


@pytest.mark.parametrize(
    ("auth_task", "alternative", "employee"),
    [(BUILD_AUTH, BUY_AUTH, "emp_4"), (BUY_AUTH, BUILD_AUTH, "emp_2")],
)
def test_compliance_audit_workable_on_either_auth_path(hard_env, auth_task, alternative, employee):
    """The audit (added on day 9) must not stay blocked by the auth path not taken."""
    for task_id in ("task_1", "task_2", "task_4", "task_6"):
        task = _task(hard_env, task_id)
        task.status, task.remaining_effort = "done", 0.0
    _task(hard_env, auth_task).remaining_effort = 0.1

    hard_env.step(ProjectAction(assignments=[Assignment(employee_id=employee, task_id=auth_task)]))
    assert _task(hard_env, auth_task).status == "done"
    assert _task(hard_env, alternative).status == "cancelled"

    _advance_to_day(hard_env, 9)
    audit = _task(hard_env, COMPLIANCE_AUDIT)
    assert not hard_env._has_unmet_dependencies(audit)

    hard_env.step(
        ProjectAction(assignments=[Assignment(employee_id="emp_5", task_id=COMPLIANCE_AUDIT)])
    )
    assert _task(hard_env, COMPLIANCE_AUDIT).status == "in_progress"


def test_qa_waits_for_the_auth_decision(hard_env):
    qa = _task(hard_env, "task_11")
    assert BUILD_AUTH in qa.dependencies
    assert BUY_AUTH in qa.dependencies
    assert COMPLIANCE_AUDIT not in qa.dependencies


# --- #45: the hard grader's extra burnout penalty is deliberate --------------


def _graded_state(burnout):
    return ProjectState(
        day=10,
        total_days=22,
        task_id="hard",
        tasks=[
            TaskState(
                id="task_16",
                required_skill="devops",
                original_effort=1.0,
                remaining_effort=0.0,
                status="done",
                is_critical_path=True,
            ),
            # Unfinished work keeps the score below the 1.0 clamp
            TaskState(id="task_x", required_skill="qa", original_effort=8.0, remaining_effort=8.0),
        ],
        employees=[EmployeeState(id=f"emp_{i}", burnout=burnout) for i in range(4)],
    )


def test_hard_burnout_penalty_applies_only_above_the_step_reward_threshold():
    assert BURNOUT_PENALTY_THRESHOLD == AdaptiveProjectManagerEnv.PENALTY_BURNOUT_THRESHOLD
    hotfix_bonus = 0.03
    for burnout in (0.0, 0.3, 0.6):
        state = _graded_state(burnout)
        assert grade_hard(state) == pytest.approx(compute_final_score(state) + hotfix_bonus)


def test_hard_burnout_cost_is_convex_and_bounded():
    # Marginal cost per unit of burnout: 0.15 (team health) below 0.6,
    # 0.15 + 0.25 above it; the extra term is at most 0.25 * 0.4 = 0.10.
    scores = {b: grade_hard(_graded_state(b)) for b in (0.2, 0.6, 1.0)}

    assert scores[0.2] - scores[0.6] == pytest.approx(0.4 * 0.15)
    assert scores[0.6] - scores[1.0] == pytest.approx(0.4 * (0.15 + 0.25))
    extra = compute_final_score(_graded_state(1.0)) + 0.03 - scores[1.0]
    assert extra == pytest.approx(0.10)
