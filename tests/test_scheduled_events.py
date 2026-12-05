"""Tests for scheduled events in the medium and hard scenarios."""

from models import ProjectAction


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
