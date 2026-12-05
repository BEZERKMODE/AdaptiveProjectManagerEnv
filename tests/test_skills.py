"""Tests for the skill-match helper and the related-skills table."""

import pytest

from apm_env.models import ProjectAction
from apm_env.server.environment import AdaptiveProjectManagerEnv
from apm_env.tasks import TASK_REGISTRY
from apm_env.tasks.skills import (
    EXACT_MATCH,
    KNOWN_SKILLS,
    NO_MATCH,
    RELATED_MATCH,
    RELATED_SKILLS,
    related_skills,
    skill_match,
)


def _scenario_skills(config):
    skills = set(config.get("contractor_skills", ()))
    for emp in config["employees"]:
        skills.update(emp.skills if hasattr(emp, "skills") else emp["skills"])
    tasks = list(config["tasks"]) + [
        e["task"] for e in config["scheduled_events"] if e["type"] == "add_task"
    ]
    for task in tasks:
        skills.add(
            task.required_skill if hasattr(task, "required_skill") else task["required_skill"]
        )
    for event in config["scheduled_events"]:
        skills.update(event.get("affected_skills", ()))
    return skills


@pytest.mark.parametrize("task_id", ["easy", "medium", "hard"])
def test_every_skill_of_the_shipped_scenarios_is_known(task_id):
    assert _scenario_skills(TASK_REGISTRY[task_id]()) <= KNOWN_SKILLS


def test_default_contractor_skills_are_known():
    assert set(AdaptiveProjectManagerEnv.CONTRACTOR_SKILLS) <= KNOWN_SKILLS


def test_every_known_skill_has_an_entry():
    assert set(RELATED_SKILLS) == KNOWN_SKILLS


def test_relation_is_symmetric_and_irreflexive():
    for skill, others in RELATED_SKILLS.items():
        assert skill not in others
        for other in others:
            assert skill in related_skills(other)


def test_exact_match():
    assert skill_match("backend", ["frontend", "backend"]) == EXACT_MATCH


def test_related_match():
    assert skill_match("qa", ["testing"]) == RELATED_MATCH
    assert skill_match("testing", ["qa"]) == RELATED_MATCH


def test_exact_beats_related():
    assert skill_match("api", ["backend", "api"]) == EXACT_MATCH


def test_unrelated_skill_is_no_match():
    assert skill_match("documentation", ["backend", "api"]) == NO_MATCH


def test_substring_is_no_longer_a_partial_match():
    # The old rule gave 0.5 whenever one skill name contained the other.
    assert skill_match("testing", ["test"]) == NO_MATCH
    assert skill_match("backend_api", ["api"]) == NO_MATCH


def test_unknown_skill_only_matches_exactly():
    assert related_skills("cobol") == frozenset()
    assert skill_match("cobol", ["cobol"]) == EXACT_MATCH
    assert skill_match("cobol", ["backend"]) == NO_MATCH


def test_related_skill_works_at_half_speed(easy_env):
    """Carol (testing, frontend) on the ui_design task: related match."""
    task = easy_env._tasks_by_id()["task_1"]
    carol = easy_env._employees_by_id()["emp_3"]
    carol.assigned_task_id = task.id
    carol.days_on_current_task = 1  # past ramp-up
    task.assigned_employees = [carol.id]

    assert easy_env._calculate_productivity(task) == pytest.approx(RELATED_MATCH)


def test_related_skill_avoids_technical_debt(medium_env):
    """A lone related-skill worker meets the quality bar, so no bug is spawned."""
    task = medium_env._tasks_by_id()["task_2"]  # api
    task.assigned_employees = ["emp_3"]  # Carol: database, backend
    medium_env._check_task_quality(task)
    assert medium_env._pending_bugs == []

    task.assigned_employees = ["emp_1"]  # Alice: frontend, ui_design (unrelated)
    medium_env._check_task_quality(task)
    assert len(medium_env._pending_bugs) == 1


def test_unrelated_skill_does_no_work(easy_env):
    """Bob (backend, database) on the ui_design task contributes nothing."""
    task = easy_env._tasks_by_id()["task_1"]
    action = ProjectAction(assignments=[{"employee_id": "emp_2", "task_id": task.id}])
    easy_env.step(action)
    # Effort uncertainty rescaled the task when Bob started; he did no work
    after_first_day = task.remaining_effort
    easy_env.step(action)

    assert task.status == "in_progress"
    assert task.remaining_effort == pytest.approx(after_first_day)
