"""Tests for the grading functions."""

from graders import grade_easy, grade_hard, grade_medium
from models import EmployeeState, ProjectState, TaskState


def _task(i: int, status: str, effort: float = 2.0, **kwargs) -> TaskState:
    remaining = 0.0 if status == "done" else effort
    return TaskState(
        id=f"task_{i}",
        required_skill="test",
        status=status,
        original_effort=effort,
        remaining_effort=remaining,
        **kwargs,
    )


def test_grade_easy_perfect():
    """A perfectly completed easy project scores high."""
    state = ProjectState(
        day=10,
        total_days=12,
        budget_total=50000.0,
        budget_spent=30000.0,
        tasks=[_task(i, "done", is_critical_path=True, priority="high") for i in range(5)],
        employees=[EmployeeState(id=f"emp_{i}", skills=["test"], burnout=0.1) for i in range(3)],
        risks=[],
        stakeholder_satisfaction=1.0,
        task_id="easy",
    )

    score = grade_easy(state)
    assert 0.0 <= score <= 1.0
    assert score > 0.7


def test_grade_easy_failed():
    """A failed easy project scores low."""
    state = ProjectState(
        day=12,
        total_days=12,
        budget_total=50000.0,
        budget_spent=50000.0,  # Budget exhausted
        tasks=[_task(i, "todo", is_critical_path=True, priority="high") for i in range(5)],
        employees=[EmployeeState(id=f"emp_{i}", skills=["test"], burnout=0.9) for i in range(3)],
        risks=[],
        stakeholder_satisfaction=0.3,
        task_id="easy",
    )

    score = grade_easy(state)
    assert 0.0 <= score <= 1.0
    assert score < 0.5


def test_grader_bounds():
    """Graders always return values in [0, 1]."""
    for task_id, grader in [("easy", grade_easy), ("medium", grade_medium), ("hard", grade_hard)]:
        # Empty state
        score = grader(ProjectState(task_id=task_id))
        assert 0.0 <= score <= 1.0

        # Fully completed
        state = ProjectState(
            day=5,
            total_days=30,
            budget_total=100000.0,
            budget_spent=10000.0,
            tasks=[_task(1, "done", is_critical_path=True)],
            employees=[EmployeeState(id="e1", skills=["test"], burnout=0.0)],
            stakeholder_satisfaction=1.0,
            task_id=task_id,
        )
        score = grader(state)
        assert 0.0 <= score <= 1.0
