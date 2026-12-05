"""Tests for the Pydantic models."""

from apm_env.models import (
    Assignment,
    EmployeeState,
    ProjectAction,
    ProjectObservation,
    TaskState,
)


def test_task_state():
    task = TaskState(
        id="task_1",
        name="Test Task",
        priority="high",
        status="todo",
        required_skill="backend",
        remaining_effort=3.0,
        original_effort=3.0,
        dependencies=["task_0"],
        is_critical_path=True,
    )
    assert task.id == "task_1"
    assert task.priority == "high"
    assert task.remaining_effort == 3.0


def test_employee_state():
    emp = EmployeeState(
        id="emp_1",
        name="Alice",
        skills=["frontend", "backend"],
        available=True,
        workload=0.5,
        burnout=0.2,
    )
    assert emp.id == "emp_1"
    assert "frontend" in emp.skills
    assert emp.burnout == 0.2


def test_project_action():
    action = ProjectAction(
        assignments=[
            Assignment(employee_id="emp_1", task_id="task_1"),
            Assignment(employee_id="emp_2", task_id="task_2"),
        ],
        reprioritized_tasks=["task_3"],
        contingency_action="request_overtime",
    )
    assert len(action.assignments) == 2
    assert action.contingency_action == "request_overtime"


def test_project_observation():
    obs = ProjectObservation(
        day=5,
        days_remaining=10,
        budget_remaining=50000.0,
        project_completion=0.3,
        blocked_tasks=1,
        overdue_tasks=0,
        average_burnout=0.15,
        tasks=[],
        employees=[],
        risks=[],
        message="Test message",
    )
    assert obs.day == 5
    assert obs.project_completion == 0.3


def test_employee_base_productivity_defaults():
    assert EmployeeState(id="e").base_productivity == 1.0
    # Configs that only set productivity_modifier keep it as their base productivity.
    assert EmployeeState(id="e", productivity_modifier=0.9).base_productivity == 0.9
    explicit = EmployeeState(id="e", base_productivity=0.8, productivity_modifier=0.96)
    assert explicit.base_productivity == 0.8
