"""Daily work: progress, productivity and technical debt."""

from typing import Dict, List, Optional, Tuple

from ...models import EmployeeState, TaskState
from ...tasks.skills import skill_match
from .base import EngineState


class WorkMixin(EngineState):
    """Daily work: progress, productivity and technical debt."""

    def _check_task_quality(
        self, task: TaskState, employees_by_id: Optional[Dict[str, EmployeeState]] = None
    ) -> None:
        """
        Check if a completed task was rushed or done with poor skill match.
        If so, schedule a bug task to spawn later via technical debt.
        Immunity granted if Pair Programming (2+ developers) is utilized!

        Callers can pass a prebuilt employees_by_id index.
        """
        ps = self._project

        if not task.assigned_employees:
            return

        # Pair-programming immunity
        # Assigning multiple people to a task nullifies tech debt completely
        # as a strategic defense mechanism to counter the coordination tax.
        if len(task.assigned_employees) >= 2:
            return

        # Calculate quality based on skill match (tasks/skills.py)
        if employees_by_id is None:
            employees_by_id = self._employees_by_id()
        skill_scores = []
        for emp_id in task.assigned_employees:
            emp = employees_by_id.get(emp_id)
            if not emp:
                continue
            skill_scores.append(skill_match(task.required_skill, emp.skills, emp.skill_levels))

        avg_skill = sum(skill_scores) / len(skill_scores) if skill_scores else 0.0

        # Penalize quality for overtime
        if ps.overtime_active:
            avg_skill *= self.TECH_DEBT_OVERTIME_PENALTY

        if avg_skill < self.TECH_DEBT_QUALITY_THRESHOLD:
            # Task was rushed or done poorly. Spawn a bug!
            bug_effort = max(1.0, task.original_effort * self.TECH_DEBT_BUG_EFFORT_RATIO)
            delay = self._tech_debt_rng.randint(self.TECH_DEBT_MIN_DELAY, self.TECH_DEBT_MAX_DELAY)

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

    def _process_pending_bugs(self) -> None:
        """Add any triggered bugs to the task list."""
        ps = self._project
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
        ps = self._project
        newly_completed = []
        # Working adds no tasks or employees (bugs from technical debt are only
        # scheduled), so one index of each serves the whole loop
        tasks_by_id = self._tasks_by_id()
        employees_by_id = self._employees_by_id()
        # Team-wide communication overhead (optional): fixed for the day
        # before any task finishes
        team_factor = self._communication_factor(tasks_by_id)

        for task in ps.tasks:
            if task.status != "in_progress":
                continue

            if not task.assigned_employees:
                continue

            # Calculate productivity
            productivity = self._calculate_productivity(task, employees_by_id)
            if team_factor != 1.0:
                productivity *= team_factor

            # Increment ramp-up counters for all assigned employees
            # (after productivity calc so day 0 = penalty, day 1+ = full speed)
            for emp_id in task.assigned_employees:
                emp = employees_by_id.get(emp_id)
                if emp is not None:
                    emp.days_on_current_task += 1

            # Practice (optional): today's work raises proficiency from tomorrow
            if self.SKILL_PRACTICE:
                self._practice(task, employees_by_id)

            # Work quality (optional): today's work at today's quality
            if self.QUALITY_TRACKING:
                self._record_quality(task, productivity, employees_by_id)

            # Apply work
            task.remaining_effort -= productivity
            self._work_done[task.id] = self._work_done.get(task.id, 0.0) + productivity

            # Check if completed
            if task.remaining_effort <= 0:
                task.remaining_effort = 0
                task.status = "done"
                ps.completed_tasks.append(task.id)
                newly_completed.append(task.id)
                if self.QUALITY_TRACKING:
                    self._finish_quality(task)

                # Check if completion quality triggers technical debt (a
                # scenario setting, so aliases behave like their canonical id)
                if self.TECHNICAL_DEBT:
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

    def _working_today(self, tasks_by_id: Optional[Dict[str, TaskState]] = None) -> int:
        """People who work today: available and assigned to a task in progress."""
        if tasks_by_id is None:
            tasks_by_id = self._tasks_by_id()
        count = 0
        for emp in self._project.employees:
            if not emp.available or emp.assigned_task_id is None:
                continue
            task = tasks_by_id.get(emp.assigned_task_id)
            if task is not None and task.status == "in_progress":
                count += 1
        return count

    def _communication_factor(self, tasks_by_id: Optional[Dict[str, TaskState]] = None) -> float:
        """
        Today's team-wide productivity multiplier (COMMUNICATION_OVERHEAD).

        1 / (1 + COMMUNICATION_OVERHEAD x n(n-1)/2), where n is the number of
        people working today (_working_today) and n(n-1)/2 the number of
        communication channels between them (Brooks's law). It applies to all
        work on top of the per-task coordination factor, which only counts
        the people on the same task. 1.0 when the option is 0 (the default)
        or at most one person works.
        """
        rate = self.COMMUNICATION_OVERHEAD
        if rate <= 0:
            return 1.0
        n = self._working_today(tasks_by_id)
        channels = n * (n - 1) / 2
        return 1 / (1 + rate * channels)

    def _practice(self, task: TaskState, employees_by_id: Dict[str, EmployeeState]) -> None:
        """
        Raise the proficiency of today's workers in the task's skill (SKILL_PRACTICE).

        Every available employee assigned to the task (those who worked on it
        today, see _calculate_productivity) who has a level for its
        required_skill gains SKILL_PRACTICE_RATE, up to SKILL_PRACTICE_CAP; a
        level already above the cap is left alone. Skills without a level are
        already at 1.0, and related-skill work trains nothing. Deterministic,
        and called after today's productivity, so the gain counts from the
        next day.
        """
        skill = task.required_skill
        for emp_id in task.assigned_employees:
            emp = employees_by_id.get(emp_id)
            if emp is None or not emp.available or skill not in emp.skill_levels:
                continue
            level = emp.skill_levels[skill]
            if level < self.SKILL_PRACTICE_CAP:
                emp.skill_levels[skill] = min(
                    self.SKILL_PRACTICE_CAP, level + self.SKILL_PRACTICE_RATE
                )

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

            # Skill match: 1 exact, 0.5 related skill, 0 otherwise, scaled by the
            # employee's proficiency in that skill if they have levels (tasks/skills.py)
            skill_score = skill_match(task.required_skill, emp.skills, emp.skill_levels)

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

    def _expire_productivity_penalties(self) -> None:
        """Drop timed productivity penalties whose last day has passed."""
        day = self._project.day
        expired = [p for p in self._productivity_penalties if day >= p["until_day"]]
        if expired:
            self._productivity_penalties = [
                p for p in self._productivity_penalties if day < p["until_day"]
            ]
            self._messages.append("Burnout productivity penalty has worn off")

    def _refresh_productivity_modifiers(self) -> None:
        """
        Recompute each employee's effective productivity modifier for today.

        The modifier is derived from the stored base productivity rather than
        accumulated: active timed penalties (from burnout_check events) are
        multiplied in, and the overtime boost is a flat +20% on overtime days.
        Both disappear once they no longer apply.
        """
        ps = self._project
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
