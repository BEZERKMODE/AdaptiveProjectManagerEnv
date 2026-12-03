"""
Skill proficiency levels (plan #97): EmployeeState.skill_levels.

A skill's credit for a task (1.0 exact, 0.5 related) is multiplied by the
employee's level in that skill; a skill without a level counts as 1.0, so
employees without levels (every shipped scenario) match exactly as before.
"""

import itertools
from typing import Any, Dict

import pytest
import yaml

from apm_env.models import Assignment, EmployeeState, ProjectAction, TaskState
from apm_env.server.environment import AdaptiveProjectManagerEnv
from apm_env.tasks import TASK_REGISTRY, get_easy_task, validate_scenario
from apm_env.tasks.loader import build_scenario, scenario_path
from apm_env.tasks.skills import (
    EXACT_MATCH,
    KNOWN_SKILLS,
    NO_MATCH,
    RELATED_MATCH,
    related_skills,
    skill_match,
)
from inference import build_user_prompt

CONTRACTOR_SKILLS = AdaptiveProjectManagerEnv.CONTRACTOR_SKILLS


# --- skill_match ---------------------------------------------------------------


def _old_skill_match(required: str, skills) -> float:
    """skill_match before proficiency levels existed."""
    skills = set(skills)
    if required in skills:
        return EXACT_MATCH
    if skills & related_skills(required):
        return RELATED_MATCH
    return NO_MATCH


@pytest.mark.parametrize("required", sorted(KNOWN_SKILLS))
def test_without_levels_the_match_is_unchanged(required):
    for pair in itertools.combinations(sorted(KNOWN_SKILLS), 2):
        expected = _old_skill_match(required, pair)
        assert skill_match(required, pair) == expected
        assert skill_match(required, pair, {}) == expected
        # Level 1.0 is the same as no level
        assert skill_match(required, pair, dict.fromkeys(pair, 1.0)) == expected


@pytest.mark.parametrize(
    "required, skills, levels, expected",
    [
        ("backend", ["backend"], {"backend": 0.6}, 0.6),
        ("backend", ["backend"], {"backend": 0.0}, 0.0),
        ("api", ["backend"], {"backend": 0.6}, 0.3),  # related: 0.5 x 0.6
        # The best credit wins: a weak exact skill vs a strong related one
        ("backend", ["backend", "api"], {"backend": 0.3}, 0.5),
        ("backend", ["backend", "api"], {"backend": 0.8, "api": 0.4}, 0.8),
        ("qa", ["frontend"], {"frontend": 0.9}, 0.0),
    ],
)
def test_levels_scale_the_credit(required, skills, levels, expected):
    assert skill_match(required, skills, levels) == pytest.approx(expected)


# --- The engine uses them ------------------------------------------------------------


def _with_levels(monkeypatch, levels: Dict[str, Dict[str, float]], base: str = "easy") -> None:
    make = TASK_REGISTRY[base]

    def scenario() -> Dict[str, Any]:
        config = make()
        for emp in config["employees"]:
            emp.skill_levels = dict(levels.get(emp.id, {}))
        return config

    monkeypatch.setitem(TASK_REGISTRY, base, scenario)


def test_productivity_follows_the_level(monkeypatch):
    _with_levels(monkeypatch, {"emp_2": {"backend": 0.6}})
    env = AdaptiveProjectManagerEnv()
    env.reset(task_id="easy")
    env.step(ProjectAction(assignments=[Assignment(employee_id="emp_2", task_id="task_2")]))
    task = env._tasks_by_id()["task_2"]
    # Past ramp-up: 0.6 of a day's work
    assert env._calculate_productivity(task) == pytest.approx(0.6)
    before = task.remaining_effort
    env.step(ProjectAction())
    assert before - task.remaining_effort == pytest.approx(0.6)


def test_low_proficiency_causes_technical_debt(monkeypatch):
    # Below the 0.5 quality threshold, a finished task spawns a bug (medium/hard)
    # Carol: database and backend (related to database, so 0.5 x its level)
    _with_levels(monkeypatch, {"emp_3": {"database": 0.4, "backend": 0.4}}, base="medium")
    env = AdaptiveProjectManagerEnv()
    env.reset(task_id="medium")
    task = env._tasks_by_id()["task_3"]  # database
    task.assigned_employees = ["emp_3"]
    env._check_task_quality(task)
    assert len(env._pending_bugs) == 1

    env.reset(task_id="medium")
    env._employees_by_id()["emp_3"].skill_levels = {"database": 0.5, "backend": 0.4}
    task = env._tasks_by_id()["task_3"]
    task.assigned_employees = ["emp_3"]
    env._check_task_quality(task)
    assert env._pending_bugs == []


def test_shipped_scenarios_have_no_levels(env):
    assert all(e.skill_levels == {} for e in env.get_project_state().employees)


# --- Validation and loading --------------------------------------------------------


def test_a_level_must_be_for_one_of_the_employees_skills():
    config = get_easy_task()
    config["employees"][0].skill_levels = {"backend": 0.5}  # Alice: frontend, ui_design
    with pytest.raises(ValueError, match="has a level for skill 'backend', which is not one of"):
        validate_scenario(config, contractor_skills=CONTRACTOR_SKILLS)


@pytest.mark.parametrize("level", [-0.1, 1.2, "high"])
def test_a_level_must_be_from_0_to_1(level):
    config = get_easy_task()
    config["employees"] = [e.model_dump() for e in config["employees"]]
    config["employees"][0]["skill_levels"] = {"frontend": level}
    with pytest.raises(ValueError, match="expected a number from 0 to 1"):
        validate_scenario(config, contractor_skills=CONTRACTOR_SKILLS)
    with pytest.raises(ValueError):
        EmployeeState(id="e", skills=["frontend"], skill_levels={"frontend": level})


def test_levels_load_from_a_scenario_file():
    data = yaml.safe_load(scenario_path("easy").read_text(encoding="utf-8"))
    data["employees"][0]["skill_levels"] = {"frontend": 0.7}
    config = build_scenario(data)
    assert config["employees"][0].skill_levels == {"frontend": 0.7}


# --- The LLM prompt -----------------------------------------------------------------


def _prompt(employees) -> str:
    return build_user_prompt(
        day=1,
        days_remaining=5,
        budget_remaining=1000.0,
        project_completion=0.0,
        average_burnout=0.0,
        tasks=[TaskState(id="t", required_skill="qa", original_effort=1, remaining_effort=1)],
        employees=employees,
        message="",
    )


def test_the_user_prompt_shows_levels_only_when_there_are_some():
    plain = EmployeeState(id="e1", name="A", skills=["frontend", "qa"])
    skilled = EmployeeState(
        id="e2", name="B", skills=["frontend", "qa"], skill_levels={"qa": 0.4, "frontend": 0.75}
    )
    assert "proficiency" not in _prompt([plain])
    prompt = _prompt([plain, skilled])
    assert "skills=['frontend', 'qa'] | proficiency={frontend: 0.75, qa: 0.40} |" in prompt
    assert "(proficiency: a skill's credit for a task, 100% exact or 50% related" in prompt
