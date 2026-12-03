"""The agent's assignment and reprioritization decisions."""

from typing import Dict, List

from ...models import Assignment
from .base import EngineState


class AssignmentsMixin(EngineState):
    """The agent's assignment and reprioritization decisions."""

    def _process_reprioritization(self, task_ids: List[str]) -> None:
        """
        Escalate tasks to critical priority (and onto the critical path).

        Escalation is limited to MAX_REPRIORITIZATIONS tasks per episode, so it
        is a way to flag a few tasks that matter now (and, for example, keep a
        low-priority task from being deferred), not a way to make everything
        critical. Only unresolved tasks that aren't critical yet can be
        escalated; already-critical tasks and repeats are no-ops and don't use
        up the limit. Rejections are reported in the observation message.
        """
        ps = self._project
        escalated: List[str] = []
        rejections: List[str] = []

        def reject(task_id: str, reason: str) -> None:
            entry = f"{task_id} ({reason})"
            if entry not in rejections:
                rejections.append(entry)

        tasks_by_id = self._tasks_by_id()
        for task_id in task_ids:
            task = tasks_by_id.get(task_id)
            if task is None:
                reject(task_id, "unknown task")
                continue
            if task.priority == "critical":
                continue  # Nothing to escalate
            if task.is_resolved:
                reject(task_id, f"task is {task.status}")
                continue
            if ps.reprioritizations_used >= self.MAX_REPRIORITIZATIONS:
                reject(task_id, f"escalation limit of {self.MAX_REPRIORITIZATIONS} reached")
                continue
            task.priority = "critical"
            task.is_critical_path = True
            ps.reprioritizations_used += 1
            escalated.append(task_id)

        if escalated:
            left = self.MAX_REPRIORITIZATIONS - ps.reprioritizations_used
            self._messages.append(
                f"Escalated to critical: {', '.join(escalated)} ({left} escalation(s) left)"
            )
        if rejections:
            self._messages.append("Reprioritization rejected: " + "; ".join(rejections))

    def _process_assignments(self, assignments: List[Assignment]) -> Dict[str, str]:
        """
        Process employee-task assignments.

        Assignments that can't be carried out are skipped, and each distinct
        rejection is reported in the observation message so the agent can learn
        from it.

        Returns:
            The accepted assignments that took effect, as employee_id -> task_id.
            Each employee appears once: repeating an assignment adds nothing,
            and if an employee is listed on several tasks the last accepted
            one wins.
        """
        ps = self._project
        rejections: List[str] = []
        accepted: Dict[str, str] = {}

        def reject(emp_id: str, task_id: str, reason: str) -> None:
            entry = f"{emp_id}->{task_id} ({reason})"
            if entry not in rejections:
                rejections.append(entry)

        # Assignments neither add nor remove tasks or employees
        tasks_by_id = self._tasks_by_id()
        employees_by_id = self._employees_by_id()

        for assignment in assignments:
            emp_id = assignment.employee_id
            task_id = assignment.task_id

            # Find employee
            emp = employees_by_id.get(emp_id)
            if emp is None:
                reject(emp_id, task_id, "unknown employee")
                continue

            # Check if employee is available
            if not emp.available:
                reason = (
                    "employee resting today" if emp_id in self._resting else "employee unavailable"
                )
                reject(emp_id, task_id, reason)
                continue

            # Find task
            task = tasks_by_id.get(task_id)
            if task is None:
                reject(emp_id, task_id, "unknown task")
                continue

            # Check if task is available for assignment: finished, cancelled
            # and deferred tasks can't be (re)started
            if task.is_resolved:
                reject(emp_id, task_id, f"task is {task.status}")
                continue

            # Check dependencies - can't work on blocked tasks
            if self._has_unmet_dependencies(task, tasks_by_id):
                task.status = "blocked"
                reject(emp_id, task_id, "task has unfinished dependencies")
                continue

            # Remove from previous assignment if any
            if emp.assigned_task_id and emp.assigned_task_id != task_id:
                prev_task = tasks_by_id.get(emp.assigned_task_id)
                if prev_task:
                    prev_task.assigned_employees = [
                        e for e in prev_task.assigned_employees if e != emp_id
                    ]

            # Track ramp-up: reset counter if this is a new task for the employee
            if emp.assigned_task_id != task_id:
                emp.days_on_current_task = 0  # Just assigned — ramp-up penalty applies

            # Make assignment
            emp.assigned_task_id = task_id
            if emp_id not in task.assigned_employees:
                task.assigned_employees.append(emp_id)

            # Effort estimation uncertainty: when a task starts for the first time,
            # reveal that the actual effort differs from the estimate.
            # This models the real-world fact that effort estimates are never perfect.
            # A not-yet-started task is "todo", or still "blocked" if its last
            # dependency was finished outside the normal step flow.
            if task.status in ("todo", "blocked"):
                effort_multiplier = self._effort_rng.uniform(
                    self.EFFORT_UNCERTAINTY_MIN, self.EFFORT_UNCERTAINTY_MAX
                )
                task.remaining_effort *= effort_multiplier
                if abs(effort_multiplier - 1.0) > 0.1:
                    direction = "harder" if effort_multiplier > 1.0 else "easier"
                    # In the observed (estimated) units under partial observability
                    shown = self._observed_effort_factor(task.id)
                    self._messages.append(
                        f"Task '{task.name}' turns out to be {direction} than estimated "
                        f"(effort: {task.original_effort * shown:.1f} -> "
                        f"{task.remaining_effort * shown:.1f})"
                    )

                # Apply fixed cost upfront if any
                if task.fixed_cost > 0:
                    ps.budget_spent += task.fixed_cost
                    self._messages.append(
                        f"Paid fixed cost of ${task.fixed_cost:,.2f} to begin task '{task.name}'"
                    )

            task.status = "in_progress"
            emp.workload = 1.0  # Full workload when assigned
            accepted[emp_id] = task_id

        if rejections:
            self._messages.append("Assignments rejected: " + "; ".join(rejections))
        return accepted
