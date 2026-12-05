"""Tests for how project days map onto environment steps."""

import pytest

from apm_env.models import Assignment, ProjectAction
from apm_env.tasks import TASK_REGISTRY

NO_ACTION = ProjectAction()


@pytest.mark.parametrize("task_id", ["easy", "medium", "hard"])
def test_project_of_n_days_allows_n_steps(make_env, task_id):
    env = make_env(task_id)
    total_days = TASK_REGISTRY[task_id]()["total_days"]

    steps = 0
    obs = None
    while obs is None or not obs.done:
        obs = env.step(NO_ACTION)
        steps += 1
        assert obs.day == steps
        assert obs.days_remaining == total_days - steps

    assert steps == total_days
    assert obs.days_remaining == 0
    assert f"Deadline reached on day {total_days}" in obs.message


def test_day_one_is_worked_on_the_first_step(easy_env):
    # No effort uncertainty, so the effort left shows exactly the day's work
    easy_env.EFFORT_UNCERTAINTY_MIN = easy_env.EFFORT_UNCERTAINTY_MAX = 1.0
    obs = easy_env.step(
        ProjectAction(assignments=[Assignment(employee_id="emp_1", task_id="task_1")])
    )

    assert obs.day == 1
    task = next(t for t in obs.tasks if t.id == "task_1")
    # Alice's first day on the task: a full match at the ramp-up rate
    assert task.remaining_effort == pytest.approx(task.original_effort - easy_env.RAMP_UP_PENALTY)


def test_day_one_event_fires_on_the_first_step(easy_env):
    easy_env._task_config["scheduled_events"] = [
        {
            "day": 1,
            "type": "task_effort_increase",
            "task_id": "task_1",
            "effort_increase": 1.0,
            "message": "Day-one surprise",
        }
    ]

    obs = easy_env.step(NO_ACTION)

    assert "Day-one surprise" in obs.message


def _assign_bob(env):
    return env.step(ProjectAction(assignments=[Assignment(employee_id="emp_2", task_id="task_2")]))


def test_absence_of_n_days_costs_exactly_n_days(medium_env):
    """Bob (emp_2) is unavailable for 2 days from day 6 of medium: days 6 and 7."""
    while medium_env.get_project_state().day < 5:
        medium_env.step(NO_ACTION)

    for day in (6, 7):
        obs = _assign_bob(medium_env)
        assert obs.day == day
        assert "emp_2->task_2 (employee unavailable)" in obs.message

    bob = next(e for e in obs.employees if e.id == "emp_2")
    assert bob.available  # back for day 8, already visible after day 7

    obs = _assign_bob(medium_env)
    assert obs.day == 8
    assert "rejected" not in obs.message.lower()
    assert next(t for t in obs.tasks if t.id == "task_2").status == "in_progress"
