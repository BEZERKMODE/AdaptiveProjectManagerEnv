"""End-to-end tests running complete episodes with a simple heuristic."""

import pytest

from apm_env.graders import GRADER_REGISTRY, grade_easy
from apm_env.models import Assignment, ProjectAction
from apm_env.server.environment import AdaptiveProjectManagerEnv


def test_easy_episode():
    """Run a complete easy episode with a heuristic policy."""
    env = AdaptiveProjectManagerEnv()
    obs = env.reset(task_id="easy")

    steps = 0
    while not obs.done and steps < 20:
        # Assign available employees to available tasks with a matching skill
        assignments = []
        available_emps = [e for e in obs.employees if e.available and e.assigned_task_id is None]
        available_tasks = [t for t in obs.tasks if t.status in ["todo", "in_progress"]]

        for emp in available_emps:
            for task in available_tasks:
                if task.required_skill in emp.skills:
                    assignments.append(Assignment(employee_id=emp.id, task_id=task.id))
                    available_tasks.remove(task)
                    break

        obs = env.step(ProjectAction(assignments=assignments))
        steps += 1

    assert steps <= 15

    score = grade_easy(env.get_project_state())
    assert 0.0 <= score <= 1.0


@pytest.mark.parametrize("task_id", ["easy", "medium", "hard"])
def test_heuristic_episode_scores_in_bounds(task_id):
    """A simple dependency-aware heuristic yields a valid score on every scenario."""
    env = AdaptiveProjectManagerEnv()
    obs = env.reset(task_id=task_id)

    for _ in range(30):
        if obs.done:
            break

        assignments = []
        available_emps = [e for e in obs.employees if e.available and e.assigned_task_id is None]
        available_tasks = [
            t
            for t in obs.tasks
            if t.status == "todo"
            and not any(
                dep_task.status != "done"
                for dep_id in t.dependencies
                for dep_task in obs.tasks
                if dep_task.id == dep_id
            )
        ]

        for emp in available_emps:
            for task in available_tasks:
                if task.required_skill in emp.skills:
                    assignments.append(Assignment(employee_id=emp.id, task_id=task.id))
                    available_tasks.remove(task)
                    break

        obs = env.step(ProjectAction(assignments=assignments))

    score = GRADER_REGISTRY[task_id](env.get_project_state())
    assert 0.0 <= score <= 1.0
