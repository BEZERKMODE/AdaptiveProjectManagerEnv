"""Tests for scheduled events in the medium and hard scenarios."""

from apm_env.models import Assignment, ProjectAction


def _advance_to_day(env, day):
    obs = None
    while env.get_project_state().day < day:
        obs = env.step(ProjectAction(assignments=[]))
    return obs


def test_medium_employee_unavailable(medium_env):
    """Bob (emp_2) becomes unavailable on day 6 of medium."""
    obs = _advance_to_day(medium_env, 5)
    assert next(e for e in obs.employees if e.id == "emp_2").available is True

    obs = _advance_to_day(medium_env, 6)
    assert obs.day == 6
    bob = next(e for e in obs.employees if e.id == "emp_2")
    assert bob.available is False
    assert "sick" in obs.message.lower() or "unavailable" in obs.message.lower()


def test_hard_new_task_added(hard_env):
    """The Compliance Audit task is added on day 9 of hard."""
    obs = _advance_to_day(hard_env, 8)
    assert not any("compliance" in t.name.lower() for t in obs.tasks)
    task_count_day_8 = len(obs.tasks)

    obs = _advance_to_day(hard_env, 9)
    assert obs.day == 9
    assert len(obs.tasks) == task_count_day_8 + 1
    audit = next(t for t in obs.tasks if "compliance" in t.name.lower())
    assert audit.id == "task_17"
    assert "compliance" in obs.message.lower()


def test_hard_hotfix_task_added(hard_env):
    """The Production Hotfix task is added on day 7 of hard."""
    obs = _advance_to_day(hard_env, 6)
    assert not any(t.name == "Production Hotfix" for t in obs.tasks)

    obs = _advance_to_day(hard_env, 7)
    assert obs.day == 7
    assert any(t.name == "Production Hotfix" for t in obs.tasks)


def _emp(env, emp_id):
    return next(e for e in env.get_project_state().employees if e.id == emp_id)


def test_hard_burnout_check_penalty_wears_off(hard_env):
    """The day-15 burnout check halves QA productivity for 4 days, then wears off."""
    _advance_to_day(hard_env, 14)
    for emp in hard_env.get_project_state().employees:
        emp.burnout = 0.8  # above the 0.6 threshold, below the 0.9 collapse level

    obs = _advance_to_day(hard_env, 15)
    assert "QA productivity (for 4 days)" in obs.message
    david = _emp(hard_env, "emp_4")  # testing, qa, security
    assert david.productivity_modifier == 0.5
    assert david.base_productivity == 1.0
    assert _emp(hard_env, "emp_1").productivity_modifier == 1.0  # not QA

    for day in (16, 17, 18):
        _advance_to_day(hard_env, day)
        assert david.productivity_modifier == 0.5

    obs = _advance_to_day(hard_env, 19)
    assert david.productivity_modifier == 1.0
    assert "worn off" in obs.message


def test_hard_burnout_check_skipped_when_burnout_low(hard_env):
    obs = _advance_to_day(hard_env, 15)

    assert "QA productivity" not in obs.message
    assert _emp(hard_env, "emp_4").productivity_modifier == 1.0


def test_unavailable_employee_is_fully_unassigned(medium_env):
    """Bob is working when he falls sick on day 6; his assignment state is cleared."""
    _advance_to_day(medium_env, 4)
    task_id = next(t.id for t in medium_env.get_project_state().tasks if t.status == "todo")
    medium_env.step(ProjectAction(assignments=[Assignment(employee_id="emp_2", task_id=task_id)]))
    bob = _emp(medium_env, "emp_2")
    assert bob.assigned_task_id == task_id and bob.workload == 1.0

    _advance_to_day(medium_env, 6)

    assert bob.available is False
    assert bob.assigned_task_id is None
    assert bob.workload == 0.0
    assert bob.days_on_current_task == 0


def test_employee_back_from_absence_recovers_when_idle(medium_env):
    """Bob was working before his day 6-7 absence; idle on day 8, he recovers."""
    _advance_to_day(medium_env, 4)
    task_id = next(t.id for t in medium_env.get_project_state().tasks if t.status == "todo")
    medium_env.step(ProjectAction(assignments=[Assignment(employee_id="emp_2", task_id=task_id)]))
    _advance_to_day(medium_env, 7)
    bob = _emp(medium_env, "emp_2")
    assert bob.available is True
    burnout_before = bob.burnout

    _advance_to_day(medium_env, 8)

    assert bob.burnout < burnout_before
