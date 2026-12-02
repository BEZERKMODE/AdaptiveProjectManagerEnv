"""Tests for AdaptiveProjectManagerEnv reset/step behaviour."""

import warnings

import pytest

from apm_env.models import Assignment, ProjectAction, ProjectObservation
from apm_env.server.environment import AdaptiveProjectManagerEnv


class TestReset:
    def test_reset_easy(self):
        obs = AdaptiveProjectManagerEnv().reset(task_id="easy")

        assert isinstance(obs, ProjectObservation)
        assert obs.day == 0
        assert obs.days_remaining == 12
        assert len(obs.tasks) == 5
        assert len(obs.employees) == 3
        assert obs.project_completion == 0.0
        assert obs.done is False

    def test_reset_medium(self):
        obs = AdaptiveProjectManagerEnv().reset(task_id="medium")

        assert obs.day == 0
        assert obs.days_remaining == 18
        assert len(obs.tasks) == 9
        assert len(obs.employees) == 4

    def test_reset_hard(self):
        obs = AdaptiveProjectManagerEnv().reset(task_id="hard")

        assert obs.day == 0
        assert obs.days_remaining == 22
        assert len(obs.tasks) == 15
        assert len(obs.employees) == 5


class TestStep:
    def test_step_with_assignment(self):
        env = AdaptiveProjectManagerEnv()
        obs = env.reset(task_id="easy")

        # Find an available employee and a todo task
        emp = next(e for e in obs.employees if e.available)
        task = next(t for t in obs.tasks if t.status == "todo" and not t.dependencies)

        action = ProjectAction(assignments=[Assignment(employee_id=emp.id, task_id=task.id)])
        obs = env.step(action)

        assert obs.day == 1
        assert obs.days_remaining == 11
        task_state = next(t for t in obs.tasks if t.id == task.id)
        assert task_state.status == "in_progress"

    def test_step_no_action(self, easy_env):
        obs = easy_env.step(ProjectAction(assignments=[]))

        assert obs.day == 1

    def test_task_completion(self):
        env = AdaptiveProjectManagerEnv()
        obs = env.reset(task_id="easy")

        # task_1 (Design Homepage, 2 effort) and emp_1 (Alice, has ui_design)
        task_1 = next(t for t in obs.tasks if t.id == "task_1")
        assert task_1.remaining_effort == 2.0

        action = ProjectAction(assignments=[Assignment(employee_id="emp_1", task_id="task_1")])

        for _ in range(5):  # Should be enough for 2 effort with skill match
            obs = env.step(action)
            task_1 = next(t for t in obs.tasks if t.id == "task_1")
            if task_1.status == "done":
                break

        assert task_1.status == "done"

    def test_burnout_increases(self):
        env = AdaptiveProjectManagerEnv()
        obs = env.reset(task_id="easy")

        initial_burnout = next(e for e in obs.employees if e.id == "emp_1").burnout

        action = ProjectAction(assignments=[Assignment(employee_id="emp_1", task_id="task_1")])
        for _ in range(3):
            obs = env.step(action)

        final_burnout = next(e for e in obs.employees if e.id == "emp_1").burnout
        assert final_burnout > initial_burnout

    def test_reproducibility(self):
        """Same scenario seed produces the same initial state."""
        obs1 = AdaptiveProjectManagerEnv().reset(task_id="easy")
        obs2 = AdaptiveProjectManagerEnv().reset(task_id="easy")

        assert obs1.day == obs2.day
        assert len(obs1.tasks) == len(obs2.tasks)
        for t1, t2 in zip(obs1.tasks, obs2.tasks):
            assert t1.id == t2.id
            assert t1.remaining_effort == t2.remaining_effort


class TestContingencies:
    def test_overtime_contingency(self, easy_env):
        action = ProjectAction(
            assignments=[Assignment(employee_id="emp_1", task_id="task_1")],
            contingency_action="request_overtime",
        )
        obs = easy_env.step(action)

        assert "overtime" in obs.message.lower()

    def test_hire_contractor(self):
        env = AdaptiveProjectManagerEnv()
        obs = env.reset(task_id="easy")
        initial_emp_count = len(obs.employees)

        obs = env.step(ProjectAction(assignments=[], contingency_action="hire_contractor"))

        assert len(obs.employees) == initial_emp_count + 1
        assert any(e.id == "contractor_1" for e in obs.employees)

    def test_defer_low_priority(self, medium_env):
        # Medium has low-priority tasks.
        assert any(t.priority == "low" for t in medium_env.get_project_state().tasks)

        obs = medium_env.step(
            ProjectAction(assignments=[], contingency_action="defer_low_priority_work")
        )

        low_tasks = [t for t in obs.tasks if t.priority == "low"]
        assert low_tasks
        for task in low_tasks:
            assert task.status == "deferred"


def _hire_contractor(task_id):
    env = AdaptiveProjectManagerEnv()
    env.reset(task_id=task_id)
    obs = env.step(ProjectAction(contingency_action="hire_contractor"))
    return next(e for e in obs.employees if e.id == "contractor_1")


def test_contractor_skills_come_from_the_scenario():
    assert _hire_contractor("hard").skills == ["backend", "migration", "security"]
    assert _hire_contractor("medium").skills == ["backend", "api", "testing"]
    assert _hire_contractor("easy").skills == ["frontend", "backend", "testing"]


def test_contractor_skills_default_when_scenario_omits_them():
    env = AdaptiveProjectManagerEnv()
    env.reset(task_id="easy")
    del env._task_config["contractor_skills"]
    obs = env.step(ProjectAction(contingency_action="hire_contractor"))
    contractor = next(e for e in obs.employees if e.id == "contractor_1")
    assert contractor.skills == list(AdaptiveProjectManagerEnv.CONTRACTOR_SKILLS)


def test_reset_warns_that_seed_is_ignored():
    env = AdaptiveProjectManagerEnv()
    with pytest.warns(UserWarning, match=r"reset\(seed=7\) is ignored"):
        seeded = env.reset(seed=7, task_id="medium")
    unseeded = AdaptiveProjectManagerEnv().reset(task_id="medium")
    assert seeded.tasks == unseeded.tasks


def test_reset_without_seed_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        AdaptiveProjectManagerEnv().reset(task_id="easy")
