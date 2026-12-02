"""Daily work: progress, productivity and technical debt."""

from typing import Dict, List, Optional, Tuple

from .base import EngineState

try:
    from ...models import EmployeeState, TaskState
except ImportError:
    from models import EmployeeState, TaskState


class WorkMixin(EngineState):
    """Daily work: progress, productivity and technical debt."""

    def _check_task_quality(
        self, task: TaskState, employees_by_id: Optional[Dict[str, EmployeeState]] = None
    ):
        """
        Check if a completed task was rushed or done with poor skill match.
        If so, schedule a bug task to spawn later via technical debt.
        Immunity granted if Pair Programming (2+ developers) is utilized!

        Callers can pass a prebuilt employees_by_id index.
        """
        ps = self._project_state

        if not task.assigned_employees:
            return

        # Pair-programming immunity
        # Assigning multiple people to a task nullifies tech debt completely
        # as a strategic defense mechanism to counter the coordination tax.
        if len(task.assigned_employees) >= 2:
            return

        # Calculate quality based on skill match
        if employees_by_id is None:
            employees_by_id = self._employees_by_id()
        skill_scores = []
        for emp_id in task.assigned_employees:
            emp = employees_by_id.get(emp_id)
            if not emp:
                continue
            if task.required_skill in emp.skills:
                skill_scores.append(1.0)
            elif any(s in task.required_skill or task.required_skill in s for s in emp.skills):
                skill_scores.append(0.5)
            else:
                skill_scores.append(0.0)

        avg_skill = sum(skill_scores) / len(skill_scores) if skill_scores else 0.0

        # Penalize quality for overtime
        if ps.overtime_active:
            avg_skill *= self.TECH_DEBT_OVERTIME_PENALTY

        if avg_skill < self.TECH_DEBT_QUALITY_THRESHOLD:
            # Task was rushed or done poorly. Spawn a bug!
            bug_effort = max(1.0, task.original_effort * self.TECH_DEBT_BUG_EFFORT_RATIO)
            delay = self._rng.randint(self.TECH_DEBT_MIN_DELAY, self.TECH_DEBT_MAX_DELAY)

            # Use original ID to generate deterministic bug ID
            bug_id = f"bug_{task.id}_{ps.day}"

            self._pending_bugs.append(
                {
                    "trigger_day": ps.day + delay,
                    "task": TaskState(
                        id=bug_id,
                        name=f"[BUG] Fix {task.name}",
                        description=f"Technical debt from rushing {task.name}",
                        required_skill=task.required_skill,
                        original_effort=bug_effort,
                        remaining_effort=bug_effort,
                        priority="high",
                        status="todo",
                        dependencies=[],
                        is_critical_path=False,
                    ),
                }
            )

    def _process_pending_bugs(self):
        """Add any triggered bugs to the task list."""
        ps = self._project_state
        still_pending = []
        for bug_info in self._pending_bugs:
            if ps.day >= bug_info["trigger_day"]:
                bug_task = bug_info["task"]
                ps.tasks.append(bug_task)
                self._messages.append(
                    f"TECH DEBT: Bug discovered in '{bug_task.name}'! Added to backlog."
                )
            else:
                still_pending.append(bug_info)
        self._pending_bugs = still_pending

    def _progress_work(self) -> Tuple[List[str], List[str]]:
        """Progress work on all in-progress tasks. Returns (completed, unblocked) task IDs."""
        ps = self._project_state
        newly_completed = []
        # Working adds no tasks or employees (bugs from technical debt are only
        # scheduled), so one index of each serves the whole loop
        tasks_by_id = self._tasks_by_id()
        employees_by_id = self._employees_by_id()

        for task in ps.tasks:
            if task.status != "in_progress":
                continue

            if not task.assigned_employees:
                continue

            # Calculate productivity
            productivity = self._calculate_productivity(task, employees_by_id)

            # Increment ramp-up counters for all assigned employees
            # (after productivity calc so day 0 = penalty, day 1+ = full speed)
            for emp_id in task.assigned_employees:
                emp = employees_by_id.get(emp_id)
                if emp is not None:
                    emp.days_on_current_task += 1

            # Apply work
            task.remaining_effort -= productivity

            # Check if completed
            if task.remaining_effort <= 0:
                task.remaining_effort = 0
                task.status = "done"
                ps.completed_tasks.append(task.id)
                newly_completed.append(task.id)

                # Check if completion quality triggers technical debt (medium/hard only)
                if ps.task_id in ("medium", "hard"):
                    self._check_task_quality(task, employees_by_id)

                # Check for mutually exclusive tasks (Buy vs Build)
                if task.mutually_exclusive_with:
                    mx_task = tasks_by_id.get(task.mutually_exclusive_with)
                    if mx_task and mx_task.status != "done" and mx_task.status != "cancelled":
                        mx_task.status = "cancelled"
                        mx_task.remaining_effort = 0
                        mx_task.assigned_employees = []
                        self._messages.append(
                            f"Branching Decision: '{task.name}' completed. Autocanceling alternative '{mx_task.name}'."
                        )

                        # Strip the cancelled task from all downstream dependencies
                        for other in ps.tasks:
                            if mx_task.id in other.dependencies:
                                other.dependencies.remove(mx_task.id)

                # Free up assigned employees
                for emp_id in task.assigned_employees:
                    emp = employees_by_id.get(emp_id)
                    if emp is not None:
                        emp.assigned_task_id = None
                        emp.workload = 0.0
                        emp.days_on_current_task = 0
                task.assigned_employees = []

        # Re-derive blocked/todo from dependencies: tasks whose last dependency
        # finished today are unblocked, and tasks added today by events start
        # out blocked if they need to.
        newly_unblocked = self._sync_blocked_statuses()

        return newly_completed, newly_unblocked

    def _calculate_productivity(
        self, task: TaskState, employees_by_id: Optional[Dict[str, EmployeeState]] = None
    ) -> float:
        """
        Calculate productivity for a task.

        productivity = sum(skill_match_scores) * coordination_factor
        coordination_factor = 1 / (1 + 0.15 * (n_assigned - 1))

        Callers can pass a prebuilt employees_by_id index.
        """
        if employees_by_id is None:
            employees_by_id = self._employees_by_id()

        skill_scores = []
        for emp_id in task.assigned_employees:
            emp = employees_by_id.get(emp_id)
            if emp is None or not emp.available:
                continue

            # Calculate skill match
            if task.required_skill in emp.skills:
                skill_score = 1.0  # Exact match
            elif any(s in task.required_skill or task.required_skill in s for s in emp.skills):
                skill_score = 0.5  # Partial match
            else:
                skill_score = 0.0  # No match (still can contribute minimally)

            # Apply productivity modifier (burnout effects, etc.)
            skill_score *= emp.productivity_modifier

            # Apply burnout penalty
            if emp.burnout > self.BURNOUT_PRODUCTIVITY_THRESHOLD:
                skill_score *= self.BURNOUT_PRODUCTIVITY_PENALTY

            # Apply ramp-up penalty on first day of new task
            if emp.days_on_current_task == 0:
                skill_score *= self.RAMP_UP_PENALTY

            skill_scores.append(skill_score)

        if not skill_scores:
            return 0.0

        # Coordination factor
        n_assigned = len(skill_scores)
        coordination_factor = 1 / (1 + self.COORDINATION_OVERHEAD * (n_assigned - 1))

        return sum(skill_scores) * coordination_factor

    def _expire_productivity_penalties(self):
        """Drop timed productivity penalties whose last day has passed."""
        day = self._project_state.day
        expired = [p for p in self._productivity_penalties if day >= p["until_day"]]
        if expired:
            self._productivity_penalties = [
                p for p in self._productivity_penalties if day < p["until_day"]
            ]
            self._messages.append("Burnout productivity penalty has worn off")

    def _refresh_productivity_modifiers(self):
        """
        Recompute each employee's effective productivity modifier for today.

        The modifier is derived from the stored base productivity rather than
        accumulated: active timed penalties (from burnout_check events) are
        multiplied in, and the overtime boost is a flat +20% on overtime days.
        Both disappear once they no longer apply.
        """
        ps = self._project_state
        # Active penalty factors per employee, in the order they were imposed
        factors: Dict[str, List[float]] = {}
        for penalty in self._productivity_penalties:
            factors.setdefault(penalty["employee_id"], []).append(penalty["factor"])
        for emp in ps.employees:
            modifier = emp.base_productivity
            for factor in factors.get(emp.id, ()):
                modifier *= factor
            if ps.overtime_active and emp.available:
                modifier = min(
                    modifier * self.OVERTIME_PRODUCTIVITY_BOOST, self.OVERTIME_PRODUCTIVITY_CAP
                )
            emp.productivity_modifier = modifier
