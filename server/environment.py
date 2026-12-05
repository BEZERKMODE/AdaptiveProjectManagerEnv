"""
Adaptive Project Manager Environment Implementation.

Simulates software project management under uncertainty.
"""

import random
import warnings
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State

try:
    from ..graders import GRADER_REGISTRY, SCORING_VERSION
    from ..models import (
        Assignment,
        EmployeeState,
        ProjectAction,
        ProjectObservation,
        ProjectState,
        RiskState,
        TaskState,
    )
    from ..tasks import TASK_REGISTRY, validate_scenario
except ImportError:
    from graders import GRADER_REGISTRY, SCORING_VERSION
    from models import (
        Assignment,
        EmployeeState,
        ProjectAction,
        ProjectObservation,
        ProjectState,
        RiskState,
        TaskState,
    )
    from tasks import TASK_REGISTRY, validate_scenario


class AdaptiveProjectManagerEnv(Environment):
    """
    Adaptive Project Manager Environment.

    Simulates software project management under uncertainty where agents must:
    - Assign employees to tasks based on skills
    - Handle dynamic events (employee illness, scope changes)
    - Balance workload to prevent burnout
    - Complete critical path tasks before deadline

    Time: each step() is one working day. reset() leaves the project at day 0
    (nothing worked yet); the first step works day 1, and a project of
    total_days days ends after at most total_days steps. Observations report
    the day just worked and days_remaining = total_days - day. A scheduled
    event for day d fires at the start of day d, before that day's work.

    Example:
        >>> env = AdaptiveProjectManagerEnv()
        >>> obs = env.reset(task_id="easy")
        >>> action = ProjectAction(assignments=[Assignment(employee_id="emp_1", task_id="task_1")])
        >>> obs = env.step(action)
    """

    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    # --- Configurable Constants ---
    # Burnout mechanics
    BURNOUT_WORK_RATE = 0.15  # Burnout increase per day of work
    BURNOUT_RECOVERY_RATE = 0.05  # Burnout decrease per day of rest
    BURNOUT_OVERTIME_RATE = 0.10  # Additional burnout from overtime
    BURNOUT_PRODUCTIVITY_THRESHOLD = 0.8  # Burnout level that triggers productivity penalty
    BURNOUT_PRODUCTIVITY_PENALTY = 0.5  # Productivity multiplier when burned out
    BURNOUT_COLLAPSE_THRESHOLD = 0.9  # Burnout level considered "collapsed"

    # Productivity mechanics
    COORDINATION_OVERHEAD = 0.15  # Per-extra-employee coordination penalty
    OVERTIME_PRODUCTIVITY_BOOST = 1.2  # Productivity multiplier during overtime
    OVERTIME_PRODUCTIVITY_CAP = 1.5  # Max productivity modifier from overtime
    CONTRACTOR_PRODUCTIVITY = 0.8  # Contractor productivity vs full-time
    # Default contractor skills; a scenario can override them with "contractor_skills"
    CONTRACTOR_SKILLS = ("frontend", "backend", "testing")
    RAMP_UP_PENALTY = 0.5  # Productivity multiplier on first day of new task
    EFFORT_UNCERTAINTY_MIN = 0.8  # Min effort multiplier (task easier than estimated)
    EFFORT_UNCERTAINTY_MAX = 1.4  # Max effort multiplier (task harder than estimated)

    # Reward shaping
    REWARD_CRITICAL_TASK = 5.0
    REWARD_NORMAL_TASK = 2.0
    REWARD_UNBLOCK = 1.0
    REWARD_CRITICAL_PATH_BONUS = 1.5  # Per downstream task unblocked by completing a blocker
    REWARD_SKILL_MATCH = 0.5
    PENALTY_TIME_COST = 0.25
    PENALTY_OVERDUE_CRITICAL = 3.0
    PENALTY_BURNOUT_THRESHOLD = 0.6
    PENALTY_BURNOUT_MULTIPLIER = 2.0
    PENALTY_REASSIGNMENT = 0.5
    # reward = clip(raw / REWARD_NORMALIZE_FACTOR, -1, 1). Chosen from the raw
    # reward distribution (scripts/reward_distribution.py): over 6,810 steps of
    # heuristic, idle and random rollouts the raw reward ranged from -6.5 to
    # +35.6, and /10 saturated 5% of steps (15% of the heuristic's, i.e.
    # exactly its big unblocking completions). /40 saturates none and keeps
    # the scaling linear, so returns stay proportional to the raw reward; the
    # clip only guards states no measured rollout reached.
    REWARD_NORMALIZE_FACTOR = 40.0

    # Technical debt mechanics (medium/hard only)
    TECH_DEBT_QUALITY_THRESHOLD = 0.5  # Below this, rushed work spawns bugs
    TECH_DEBT_OVERTIME_PENALTY = 0.7  # Quality multiplier when overtime is active
    TECH_DEBT_BUG_EFFORT_RATIO = 0.4  # Bug effort as fraction of original task effort
    TECH_DEBT_MIN_DELAY = 2  # Min days before bug appears
    TECH_DEBT_MAX_DELAY = 4  # Max days before bug appears

    # Emergency funding (one-time per episode)
    EMERGENCY_FUNDING_AMOUNT = 20000.0
    EMERGENCY_FUNDING_SATISFACTION_COST = 0.15

    # Escalation: tasks the agent may raise to critical per episode
    MAX_REPRIORITIZATIONS = 3

    # Scheduled-event effects
    BURNOUT_CHECK_DEFAULT_DURATION = 4  # Days a burnout_check penalty lasts if the event omits it

    def __init__(self):
        """Initialize the environment."""
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._project_state: Optional[ProjectState] = None
        self._task_config: Dict[str, Any] = {}
        self._rng: Optional[random.Random] = None
        self._previous_assignments: Dict[str, str] = {}  # employee_id -> task_id
        self._messages: List[str] = []
        self._cumulative_reward: float = 0.0
        self._done: bool = False
        self._pending_bugs: List[Dict[str, Any]] = []  # Scheduled bug tasks from tech debt
        # Temporary productivity penalties: {"employee_id", "factor", "until_day"}
        self._productivity_penalties: List[Dict[str, Any]] = []

    def reset(
        self,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        task_id: str = "easy",
        **kwargs,
    ) -> ProjectObservation:
        """
        Reset the environment with a specific task.

        Args:
            seed: Not supported yet: every scenario uses its own fixed seed, so
                passing a seed has no effect and emits a UserWarning.
            episode_id: Episode identifier (ignored, we generate our own)
            task_id: Task identifier ("easy", "medium", "hard" or aliases)
            **kwargs: Additional arguments (ignored)

        Returns:
            Initial ProjectObservation

        Raises:
            ValueError: If the task is unknown or its scenario config is invalid.
        """
        if seed is not None:
            warnings.warn(
                f"reset(seed={seed}) is ignored: each scenario uses its own fixed seed.",
                UserWarning,
                stacklevel=2,
            )

        # Normalize task_id
        task_id_normalized = task_id.lower().strip()

        # Get task configuration
        if task_id_normalized not in TASK_REGISTRY:
            raise ValueError(f"Unknown task: {task_id}. Available: {list(TASK_REGISTRY.keys())}")

        self._task_config = TASK_REGISTRY[task_id_normalized]()
        validate_scenario(self._task_config, contractor_skills=self.CONTRACTOR_SKILLS)

        # Initialize RNG with task seed for reproducibility
        self._rng = random.Random(self._task_config["seed"])

        # Reset state
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._previous_assignments = {}
        self._messages = []
        self._cumulative_reward = 0.0
        self._done = False
        self._pending_bugs = []
        self._productivity_penalties = []

        # Create project state from task config
        # Day 0: nothing has been worked yet; the first step works day 1.
        self._project_state = ProjectState(
            day=0,
            total_days=self._task_config["total_days"],
            budget_total=self._task_config["budget_total"],
            budget_original=self._task_config["budget_total"],
            budget_spent=0.0,
            tasks=[
                TaskState(**t.model_dump()) if isinstance(t, TaskState) else TaskState(**t)
                for t in self._task_config["tasks"]
            ],
            employees=[
                EmployeeState(**e.model_dump())
                if isinstance(e, EmployeeState)
                else EmployeeState(**e)
                for e in self._task_config["employees"]
            ],
            risks=[
                RiskState(**r.model_dump()) if isinstance(r, RiskState) else RiskState(**r)
                for r in self._task_config["risks"]
            ],
            completed_tasks=[],
            overtime_active=False,
            contractor_hired=False,
            low_priority_deferred=False,
            stakeholder_satisfaction=1.0,
            task_id=task_id_normalized,
        )

        self._refresh_productivity_modifiers()
        self._sync_blocked_statuses()

        # Initial message
        self._messages = [
            f"Project '{self._task_config['name']}' started. "
            f"{self._project_state.total_days} working days until the deadline."
        ]

        return self._create_observation()

    def step(self, action: ProjectAction) -> ProjectObservation:
        """
        Execute one step (one project day).

        Args:
            action: ProjectAction with assignments and contingency actions

        Returns:
            ProjectObservation with updated state
        """
        if self._project_state is None:
            raise RuntimeError("Environment not initialized. Call reset() first.")

        if self._done:
            return self._create_observation()

        self._state.step_count += 1
        self._messages = []

        # Store previous assignments for reassignment penalty
        prev_assignments = {e.id: e.assigned_task_id for e in self._project_state.employees}

        # 0. Start the next working day (day 1 on the first step); its events
        # trigger before any work is done
        self._project_state.day += 1

        # 0.5 Process any pending bug tasks from technical debt
        self._process_pending_bugs()

        # 0.75 Let timed productivity penalties from earlier events wear off
        self._expire_productivity_penalties()

        # 1. Process scheduled events for this day
        self._process_scheduled_events()

        # 2. Apply contingency actions. Overtime only lasts for the day it is
        # requested, so clear yesterday's before today's contingency runs.
        self._project_state.overtime_active = False
        self._apply_contingency(action.contingency_action)
        self._refresh_productivity_modifiers()

        # 3. Process task reprioritization
        self._process_reprioritization(action.reprioritized_tasks)

        # 4. Process assignments
        accepted_assignments = self._process_assignments(action.assignments)

        # 5. Progress work on tasks
        newly_completed, newly_unblocked = self._progress_work()

        # 6. Update burnout and workload
        self._update_burnout()

        # 7. Update budget
        self._update_budget()

        # 7.5 Employees whose absence ends today are back for tomorrow
        self._return_employees()

        # 8. Calculate reward
        raw_reward, reward_breakdown = self._calculate_reward(
            newly_completed=newly_completed,
            newly_unblocked=newly_unblocked,
            accepted_assignments=accepted_assignments,
            prev_assignments=prev_assignments,
        )
        reward = self._scale_reward(raw_reward)
        self._cumulative_reward += reward

        # 9. Update stakeholder satisfaction
        self._update_stakeholder_satisfaction()

        # 10. Check termination
        self._check_termination()

        return self._create_observation(
            reward=reward, raw_reward=raw_reward, reward_breakdown=reward_breakdown
        )

    @property
    def state(self) -> State:
        """Get the current environment state."""
        return self._state

    def get_project_state(self) -> ProjectState:
        """Get the full project state for grading."""
        if self._project_state is None:
            raise RuntimeError("Environment not initialized. Call reset() first.")
        return self._project_state

    # ========================================================================
    # Private Methods
    # ========================================================================

    def _create_observation(
        self,
        reward: float = 0.0,
        raw_reward: float = 0.0,
        reward_breakdown: Optional[Dict[str, float]] = None,
    ) -> ProjectObservation:
        """
        Create an observation from the current state.

        Observations not produced by a working step (reset, or stepping a
        finished episode) report a zero reward with an all-zero breakdown.
        """
        if reward_breakdown is None:
            reward_breakdown = dict.fromkeys(self.REWARD_COMPONENTS, 0.0)
        ps = self._project_state

        # Calculate derived values. Cancelled tasks (the buy-vs-build alternative
        # not taken) are out of scope and left out of the progress totals.
        scope = [t for t in ps.tasks if t.in_scope]
        total_effort = sum(t.original_effort for t in scope)
        completed_effort = sum(t.original_effort for t in scope if t.status == "done")
        project_completion = completed_effort / total_effort if total_effort > 0 else 0.0

        blocked_tasks = sum(1 for t in ps.tasks if t.status == "blocked")
        overdue_tasks = sum(1 for t in ps.tasks if self._is_overdue(t))

        avg_burnout = (
            sum(e.burnout for e in ps.employees) / len(ps.employees) if ps.employees else 0.0
        )

        # Critical path progress
        critical_tasks = [t for t in scope if t.is_critical_path]
        if critical_tasks:
            critical_done = sum(1 for t in critical_tasks if t.status == "done")
            critical_progress = critical_done / len(critical_tasks)
        else:
            critical_progress = 1.0

        message = " | ".join(self._messages) if self._messages else "Day progressed normally."

        # Compute final score if done. Every observation names the scoring
        # rules it was produced under, so results stay comparable.
        info: Dict[str, Any] = {
            "scoring_version": SCORING_VERSION,
            "raw_reward": raw_reward,
            "reward_breakdown": dict(reward_breakdown),
        }
        computed_final_score = None
        if self._done:
            grader = GRADER_REGISTRY.get(ps.task_id, GRADER_REGISTRY["easy"])
            computed_final_score = grader(ps)
            info["final_score"] = computed_final_score

        return ProjectObservation(
            day=ps.day,
            days_remaining=ps.total_days - ps.day,
            budget_remaining=ps.budget_total - ps.budget_spent,
            project_completion=project_completion,
            blocked_tasks=blocked_tasks,
            overdue_tasks=overdue_tasks,
            average_burnout=avg_burnout,
            tasks=[TaskState(**t.model_dump()) for t in ps.tasks],
            employees=[EmployeeState(**e.model_dump()) for e in ps.employees],
            risks=[RiskState(**r.model_dump()) for r in ps.risks],
            message=message,
            critical_path_progress=critical_progress,
            done=self._done,
            reward=reward,
            raw_reward=raw_reward,
            reward_breakdown=dict(reward_breakdown),
            metadata=info,
            final_score=computed_final_score,  # Direct field for serialization
            scoring_version=SCORING_VERSION,  # Survives HTTP, unlike metadata
        )

    def _process_scheduled_events(self):
        """Process any scheduled events for the current day."""
        ps = self._project_state
        events = self._task_config.get("scheduled_events", [])

        for event in events:
            if event["day"] != ps.day:
                continue

            event_type = event["type"]

            if event_type == "employee_unavailable":
                emp_id = event["employee_id"]
                duration = event["duration"]
                for emp in ps.employees:
                    if emp.id == emp_id:
                        emp.available = False
                        emp.unavailable_until = ps.day + duration
                        # Unassign from current task and clear the assignment
                        # state, so they come back idle (and recover) unless
                        # given new work
                        if emp.assigned_task_id:
                            for task in ps.tasks:
                                if task.id == emp.assigned_task_id:
                                    task.assigned_employees = [
                                        e for e in task.assigned_employees if e != emp_id
                                    ]
                            emp.assigned_task_id = None
                        emp.workload = 0.0
                        emp.days_on_current_task = 0
                        self._messages.append(event["message"])

            elif event_type == "task_effort_increase":
                task_id = event["task_id"]
                increase = event["effort_increase"]
                for task in ps.tasks:
                    if task.id == task_id and task.status != "done":
                        task.remaining_effort += increase
                        self._messages.append(event["message"])

            elif event_type == "add_task":
                new_task_data = event["task"]
                new_task = (
                    TaskState(**new_task_data) if isinstance(new_task_data, dict) else new_task_data
                )
                # A buy-vs-build alternative cancelled before this task arrived was
                # already stripped from existing tasks' dependencies; strip it here
                # too so it can't block the new task forever.
                cancelled = {t.id for t in ps.tasks if t.status == "cancelled"}
                new_task.dependencies = [d for d in new_task.dependencies if d not in cancelled]
                ps.tasks.append(new_task)
                self._messages.append(event["message"])

            elif event_type == "burnout_check":
                threshold = event["threshold"]
                avg_burnout = (
                    sum(e.burnout for e in ps.employees) / len(ps.employees) if ps.employees else 0
                )
                if avg_burnout > threshold:
                    # A timed effect: affected employees work at `penalty` x their
                    # normal productivity on this day and the next duration - 1
                    # days, then recover (see _refresh_productivity_modifiers).
                    affected_skills = event["affected_skills"]
                    penalty = event["productivity_penalty"]
                    duration = event.get("duration", self.BURNOUT_CHECK_DEFAULT_DURATION)
                    for emp in ps.employees:
                        if any(skill in emp.skills for skill in affected_skills):
                            self._productivity_penalties.append(
                                {
                                    "employee_id": emp.id,
                                    "factor": penalty,
                                    "until_day": ps.day + duration,
                                }
                            )
                    self._messages.append(f"{event['message']} (for {duration} days)")

            # Mark associated risk as triggered
            for risk in ps.risks:
                if risk.trigger_day == ps.day and not risk.triggered:
                    risk.triggered = True

    def _apply_contingency(self, contingency: str):
        """Apply contingency action effects."""
        ps = self._project_state

        if contingency == "request_overtime":
            # Overtime increases productivity (see _refresh_productivity_modifiers)
            # but also burnout and cost
            ps.overtime_active = True
            self._messages.append(
                "Overtime requested - productivity +20%, burnout increases faster"
            )

        elif contingency == "hire_contractor":
            if not ps.contractor_hired:
                ps.contractor_hired = True
                # Add a contractor with the scenario's contractor skills
                skills = self._task_config.get("contractor_skills", self.CONTRACTOR_SKILLS)
                contractor = EmployeeState(
                    id="contractor_1",
                    name="Contractor",
                    skills=list(skills),
                    available=True,
                    workload=0.0,
                    burnout=0.0,
                    base_productivity=self.CONTRACTOR_PRODUCTIVITY,
                    productivity_modifier=self.CONTRACTOR_PRODUCTIVITY,
                )
                ps.employees.append(contractor)
                # Contractors cost more
                ps.budget_spent += self._task_config.get("daily_burn_rate", 3000) * 2
                self._messages.append("Contractor hired - adds flexibility but increases costs")

        elif contingency == "defer_low_priority_work":
            if not ps.low_priority_deferred:
                ps.low_priority_deferred = True
                for task in ps.tasks:
                    if task.priority == "low" and task.status in ("todo", "blocked", "in_progress"):
                        # "deferred" is terminal: unblocking and assignment leave it alone.
                        task.status = "deferred"
                        # Remove any assignments and free the employees
                        for emp_id in task.assigned_employees:
                            for emp in ps.employees:
                                if emp.id == emp_id:
                                    emp.assigned_task_id = None
                                    emp.workload = 0.0
                                    emp.days_on_current_task = 0
                        task.assigned_employees = []
                self._messages.append("Low priority work deferred to focus on critical tasks")

        elif contingency == "request_emergency_funding":
            # One-time budget injection at a permanent cost to stakeholder
            # satisfaction; later requests are refused at no cost.
            if not ps.emergency_funding_used:
                ps.emergency_funding_used = True
                ps.budget_total += self.EMERGENCY_FUNDING_AMOUNT
                ps.stakeholder_satisfaction = max(
                    0.0, ps.stakeholder_satisfaction - self.EMERGENCY_FUNDING_SATISFACTION_COST
                )
                self._messages.append(
                    "Emergency funding requested - Budget +$20k, but Stakeholders are unhappy!"
                )
            else:
                self._messages.append(
                    "Emergency funding already used this episode - request refused"
                )

    def _process_reprioritization(self, task_ids: List[str]):
        """
        Escalate tasks to critical priority (and onto the critical path).

        Escalation is limited to MAX_REPRIORITIZATIONS tasks per episode, so it
        is a way to flag a few tasks that matter now (and, for example, keep a
        low-priority task from being deferred), not a way to make everything
        critical. Only unresolved tasks that aren't critical yet can be
        escalated; already-critical tasks and repeats are no-ops and don't use
        up the limit. Rejections are reported in the observation message.
        """
        ps = self._project_state
        escalated: List[str] = []
        rejections: List[str] = []

        def reject(task_id: str, reason: str) -> None:
            entry = f"{task_id} ({reason})"
            if entry not in rejections:
                rejections.append(entry)

        for task_id in task_ids:
            task = next((t for t in ps.tasks if t.id == task_id), None)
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
        ps = self._project_state
        rejections: List[str] = []
        accepted: Dict[str, str] = {}

        def reject(emp_id: str, task_id: str, reason: str) -> None:
            entry = f"{emp_id}->{task_id} ({reason})"
            if entry not in rejections:
                rejections.append(entry)

        for assignment in assignments:
            emp_id = assignment.employee_id
            task_id = assignment.task_id

            # Find employee
            emp = next((e for e in ps.employees if e.id == emp_id), None)
            if emp is None:
                reject(emp_id, task_id, "unknown employee")
                continue

            # Check if employee is available
            if not emp.available:
                reject(emp_id, task_id, "employee unavailable")
                continue

            # Find task
            task = next((t for t in ps.tasks if t.id == task_id), None)
            if task is None:
                reject(emp_id, task_id, "unknown task")
                continue

            # Check if task is available for assignment: finished, cancelled
            # and deferred tasks can't be (re)started
            if task.is_resolved:
                reject(emp_id, task_id, f"task is {task.status}")
                continue

            # Check dependencies - can't work on blocked tasks
            if self._has_unmet_dependencies(task):
                task.status = "blocked"
                reject(emp_id, task_id, "task has unfinished dependencies")
                continue

            # Remove from previous assignment if any
            if emp.assigned_task_id and emp.assigned_task_id != task_id:
                prev_task = next((t for t in ps.tasks if t.id == emp.assigned_task_id), None)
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
                effort_multiplier = self._rng.uniform(
                    self.EFFORT_UNCERTAINTY_MIN, self.EFFORT_UNCERTAINTY_MAX
                )
                task.remaining_effort *= effort_multiplier
                if abs(effort_multiplier - 1.0) > 0.1:
                    direction = "harder" if effort_multiplier > 1.0 else "easier"
                    self._messages.append(
                        f"Task '{task.name}' turns out to be {direction} than estimated "
                        f"(effort: {task.original_effort:.1f} -> {task.remaining_effort:.1f})"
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

    def _is_overdue(self, task: TaskState) -> bool:
        """
        True if the task's deadline has passed and it is still unresolved.

        The deadline is the task's deadline_day, or for critical-path tasks
        without one, the project deadline (total_days). A deadline of day d
        has passed once day d has been worked (ps.day > d). Tasks without a
        deadline that aren't on the critical path are never overdue.
        """
        ps = self._project_state
        deadline = task.deadline_day
        if deadline is None and task.is_critical_path:
            deadline = ps.total_days
        return deadline is not None and ps.day > deadline and not task.is_resolved

    def _has_unmet_dependencies(self, task: TaskState) -> bool:
        """Check if task has unmet dependencies."""
        ps = self._project_state
        for dep_id in task.dependencies:
            dep_task = next((t for t in ps.tasks if t.id == dep_id), None)
            if dep_task and dep_task.status != "done":
                return True
        return False

    def _sync_blocked_statuses(self) -> List[str]:
        """
        Keep not-yet-started tasks' status in line with their dependencies.

        A "todo" or "blocked" task becomes "blocked" while it has unmet
        dependencies and "todo" once it has none. Started, resolved and
        deferred tasks (in_progress, done, cancelled, deferred) are left alone.

        Returns:
            IDs of tasks that went from blocked to todo.
        """
        unblocked = []
        for task in self._project_state.tasks:
            if task.status not in ("todo", "blocked"):
                continue
            is_blocked = self._has_unmet_dependencies(task)
            if task.status == "blocked" and not is_blocked:
                unblocked.append(task.id)
            task.status = "blocked" if is_blocked else "todo"
        return unblocked

    def _count_downstream_blocked(self, completed_task_id: str) -> int:
        """
        Count how many tasks are transitively blocked by a given task.

        If completing task_1 unblocks task_3, which in turn would unblock task_5,
        then downstream count for task_1 = 2.

        This drives the critical path bonus: clearing a deep blocker is worth
        more than completing a leaf task.
        """
        ps = self._project_state
        count = 0
        queue = [completed_task_id]
        visited = {completed_task_id}

        while queue:
            current_id = queue.pop(0)
            for task in ps.tasks:
                if task.id in visited:
                    continue
                if current_id in task.dependencies and not task.is_resolved:
                    count += 1
                    visited.add(task.id)
                    queue.append(task.id)

        return count

    def _check_task_quality(self, task: TaskState):
        """
        Check if a completed task was rushed or done with poor skill match.
        If so, schedule a bug task to spawn later via technical debt.
        Immunity granted if Pair Programming (2+ developers) is utilized!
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
        skill_scores = []
        for emp_id in task.assigned_employees:
            emp = next((e for e in ps.employees if e.id == emp_id), None)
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

        for task in ps.tasks:
            if task.status != "in_progress":
                continue

            if not task.assigned_employees:
                continue

            # Calculate productivity
            productivity = self._calculate_productivity(task)

            # Increment ramp-up counters for all assigned employees
            # (after productivity calc so day 0 = penalty, day 1+ = full speed)
            for emp_id in task.assigned_employees:
                for emp in ps.employees:
                    if emp.id == emp_id:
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
                    self._check_task_quality(task)

                # Check for mutually exclusive tasks (Buy vs Build)
                if task.mutually_exclusive_with:
                    mx_task = next(
                        (t for t in ps.tasks if t.id == task.mutually_exclusive_with), None
                    )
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
                    for emp in ps.employees:
                        if emp.id == emp_id:
                            emp.assigned_task_id = None
                            emp.workload = 0.0
                            emp.days_on_current_task = 0
                task.assigned_employees = []

        # Re-derive blocked/todo from dependencies: tasks whose last dependency
        # finished today are unblocked, and tasks added today by events start
        # out blocked if they need to.
        newly_unblocked = self._sync_blocked_statuses()

        return newly_completed, newly_unblocked

    def _calculate_productivity(self, task: TaskState) -> float:
        """
        Calculate productivity for a task.

        productivity = sum(skill_match_scores) * coordination_factor
        coordination_factor = 1 / (1 + 0.15 * (n_assigned - 1))
        """
        ps = self._project_state

        skill_scores = []
        for emp_id in task.assigned_employees:
            emp = next((e for e in ps.employees if e.id == emp_id), None)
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

    def _update_burnout(self):
        """Update burnout levels for all employees."""
        ps = self._project_state

        for emp in ps.employees:
            if not emp.available:
                # Time away (sick leave, emergencies) is rest: recover at the rest rate.
                emp.burnout = max(0.0, emp.burnout - self.BURNOUT_RECOVERY_RATE)
                continue

            # Calculate recovery (1 if not working, 0 if working)
            recovery = 1.0 if emp.assigned_task_id is None else 0.0

            # Update burnout
            delta = self.BURNOUT_WORK_RATE * emp.workload - self.BURNOUT_RECOVERY_RATE * recovery

            # Additional burnout from overtime
            if ps.overtime_active and emp.assigned_task_id:
                delta += self.BURNOUT_OVERTIME_RATE

            emp.burnout = max(0.0, min(1.0, emp.burnout + delta))

    def _expire_productivity_penalties(self):
        """Drop timed productivity penalties whose last day has passed."""
        day = self._project_state.day
        expired = [p for p in self._productivity_penalties if day >= p["until_day"]]
        if expired:
            self._productivity_penalties = [
                p for p in self._productivity_penalties if day < p["until_day"]
            ]
            self._messages.append("Burnout productivity penalty has worn off")

    def _return_employees(self):
        """
        Make employees available again once their absence is over.

        An employee with unavailable_until = d is away up to and including
        day d - 1 and works again on day d, so an "unavailable for N days"
        event starting on day s costs exactly days s .. s + N - 1. Runs at the
        end of the step so the observation already shows them as available.
        """
        ps = self._project_state
        for emp in ps.employees:
            if emp.unavailable_until is not None and ps.day + 1 >= emp.unavailable_until:
                emp.available = True
                emp.unavailable_until = None

    def _refresh_productivity_modifiers(self):
        """
        Recompute each employee's effective productivity modifier for today.

        The modifier is derived from the stored base productivity rather than
        accumulated: active timed penalties (from burnout_check events) are
        multiplied in, and the overtime boost is a flat +20% on overtime days.
        Both disappear once they no longer apply.
        """
        ps = self._project_state
        for emp in ps.employees:
            modifier = emp.base_productivity
            for penalty in self._productivity_penalties:
                if penalty["employee_id"] == emp.id:
                    modifier *= penalty["factor"]
            if ps.overtime_active and emp.available:
                modifier = min(
                    modifier * self.OVERTIME_PRODUCTIVITY_BOOST, self.OVERTIME_PRODUCTIVITY_CAP
                )
            emp.productivity_modifier = modifier

    def _update_budget(self):
        """
        Charge today's running costs.

        Staff cost is per available employee: each is charged
        daily_burn_rate / (scenario team size), so a full team costs exactly the
        scenario's daily_burn_rate and the shipped budgets keep their meaning,
        while days an employee is away (sick, poached) aren't charged. The
        contractor costs a flat 50% of daily_burn_rate per day, and overtime
        adds a 30% premium on today's staff cost.
        """
        ps = self._project_state
        daily_rate = self._task_config.get("daily_burn_rate", 3000.0)
        team_size = max(1, len(self._task_config.get("employees", [])))
        per_employee_rate = daily_rate / team_size

        active_staff = sum(1 for e in ps.employees if e.available and e.id != "contractor_1")
        contractor_active = any(e.id == "contractor_1" and e.available for e in ps.employees)

        staff_cost = per_employee_rate * active_staff
        ps.budget_spent += staff_cost

        # Extra cost for contractor
        if contractor_active:
            ps.budget_spent += daily_rate * 0.5  # 50% premium

        # Extra cost for overtime
        if ps.overtime_active:
            ps.budget_spent += staff_cost * 0.3  # 30% overtime premium

    # Components of the raw step reward, in the order they are reported.
    REWARD_COMPONENTS = (
        "completion",
        "unblock",
        "critical_path_bonus",
        "skill_match",
        "time_cost",
        "overdue",
        "burnout",
        "reassignment",
    )

    def _calculate_reward(
        self,
        newly_completed: List[str],
        newly_unblocked: List[str],
        accepted_assignments: Dict[str, str],
        prev_assignments: Dict[str, Optional[str]],
    ) -> Tuple[float, Dict[str, float]]:
        """
        Calculate the raw (unscaled) step reward; see _scale_reward.

        Assignment-based terms only look at accepted_assignments (see
        _process_assignments): rejected and repeated assignments earn nothing,
        and neither does restating an employee's standing assignment.

        raw_reward = sum of the components (penalties are negative):
            completion          = 5 * completed critical tasks + 2 * other completed tasks
            unblock             = 1 * newly unblocked tasks
            critical_path_bonus = 1.5 * downstream tasks of each completed task
            skill_match         = 0.5 * accepted exact-skill assignments that change
                                  the employee's task (prev_assignments)
            time_cost           = -0.25
            overdue             = -3 * overdue critical-path tasks (see _is_overdue)
            burnout             = -(avg_burnout - 0.6) * 2 when avg_burnout > 0.6
            reassignment        = -0.5 * accepted moves off an in-progress task

        Returns:
            (raw_reward, breakdown), where breakdown maps every name in
            REWARD_COMPONENTS to its value and raw_reward is their sum.
        """
        ps = self._project_state
        breakdown = dict.fromkeys(self.REWARD_COMPONENTS, 0.0)

        # Reward for completed tasks, by the scenario's own priority and
        # critical flag (escalating a task doesn't make it worth more)
        for task_id in newly_completed:
            task = next((t for t in ps.tasks if t.id == task_id), None)
            if task:
                if task.original_is_critical_path or task.original_priority == "critical":
                    breakdown["completion"] += self.REWARD_CRITICAL_TASK
                else:
                    breakdown["completion"] += self.REWARD_NORMAL_TASK

        # Reward for unblocked tasks (flat per unblock)
        breakdown["unblock"] = self.REWARD_UNBLOCK * len(newly_unblocked)

        # Critical path bonus: reward completing tasks that unblock downstream work
        for task_id in newly_completed:
            downstream = self._count_downstream_blocked(task_id)
            if downstream > 0:
                breakdown["critical_path_bonus"] += self.REWARD_CRITICAL_PATH_BONUS * downstream

        # Reward for good skill matches, once per accepted assignment that
        # changes what the employee works on (a new task, or work for an idle
        # employee). Restating a standing assignment earns nothing.
        skill_match_count = 0
        for emp_id, task_id in accepted_assignments.items():
            if prev_assignments.get(emp_id) == task_id:
                continue
            emp = next((e for e in ps.employees if e.id == emp_id), None)
            task = next((t for t in ps.tasks if t.id == task_id), None)
            if emp and task and task.required_skill in emp.skills:
                skill_match_count += 1
        breakdown["skill_match"] = self.REWARD_SKILL_MATCH * skill_match_count

        # Base cost per step
        breakdown["time_cost"] = -self.PENALTY_TIME_COST

        # Penalty for critical-path tasks past their deadline (same rule as the
        # observation's overdue_tasks)
        overdue_critical = sum(1 for t in ps.tasks if t.is_critical_path and self._is_overdue(t))
        breakdown["overdue"] = -self.PENALTY_OVERDUE_CRITICAL * overdue_critical

        # Burnout penalty
        avg_burnout = (
            sum(e.burnout for e in ps.employees) / len(ps.employees) if ps.employees else 0
        )
        if avg_burnout > self.PENALTY_BURNOUT_THRESHOLD:
            breakdown["burnout"] = (
                -(avg_burnout - self.PENALTY_BURNOUT_THRESHOLD) * self.PENALTY_BURNOUT_MULTIPLIER
            )

        # Reassignment penalty: once per employee whose accepted assignment
        # moved them off a task that is still in progress
        reassignment_count = 0
        for emp_id, task_id in accepted_assignments.items():
            prev_task = prev_assignments.get(emp_id)
            if prev_task and prev_task != task_id:
                # Check if previous task is still in progress
                prev_task_obj = next((t for t in ps.tasks if t.id == prev_task), None)
                if prev_task_obj and prev_task_obj.status == "in_progress":
                    reassignment_count += 1
        breakdown["reassignment"] = -self.PENALTY_REASSIGNMENT * reassignment_count

        # Normalise -0.0 to 0.0 so the reported breakdown reads cleanly
        breakdown = {name: value + 0.0 for name, value in breakdown.items()}
        return sum(breakdown.values()), breakdown

    def _scale_reward(self, raw_reward: float) -> float:
        """
        Map a raw step reward to the bounded reward the agent receives.

        reward = clip(raw_reward / REWARD_NORMALIZE_FACTOR, -1, 1). The raw
        value is also reported (observation.raw_reward) so nothing is lost
        even if the clip ever fires.
        """
        return max(-1.0, min(1.0, raw_reward / self.REWARD_NORMALIZE_FACTOR))

    def _stakeholder_progress(self) -> float:
        """
        Delivered share of the work stakeholders track, weighted by effort.

        Stakeholders track the scenario's critical path (original_is_critical_path,
        so tasks the agent escalated don't join it) and judge it by the effort
        delivered: done tasks' original_effort over all in-scope critical
        tasks' original_effort. A scenario without critical-path tasks is
        judged on all in-scope tasks the same way. Cancelled alternatives are
        out of scope; deferred tasks count as undelivered.
        """
        scope = [t for t in self._project_state.tasks if t.in_scope]
        tracked = [t for t in scope if t.original_is_critical_path] or scope
        total = sum(t.original_effort for t in tracked)
        if total <= 0:
            return 1.0
        return sum(t.original_effort for t in tracked if t.status == "done") / total

    def _update_stakeholder_satisfaction(self):
        """
        Move stakeholder satisfaction with progress against the schedule.

        Expected progress is the share of the timeline used (day / total_days);
        actual progress is _stakeholder_progress(). On or ahead of schedule
        satisfaction rises by 0.02 (up to 1.0); behind it, it falls by 0.1 x
        the gap.
        """
        ps = self._project_state
        expected_progress = ps.day / ps.total_days
        actual_progress = self._stakeholder_progress()

        # Adjust satisfaction based on progress differential
        if actual_progress >= expected_progress:
            ps.stakeholder_satisfaction = min(1.0, ps.stakeholder_satisfaction + 0.02)
        else:
            gap = expected_progress - actual_progress
            ps.stakeholder_satisfaction = max(0.0, ps.stakeholder_satisfaction - gap * 0.1)

    def _check_termination(self):
        """Check if episode should terminate."""
        ps = self._project_state

        # Check if all tasks are resolved (done, cancelled as the losing
        # alternative, or deferred by the agent)
        all_done = all(t.is_resolved for t in ps.tasks)
        if all_done:
            self._done = True
            deferred = sum(1 for t in ps.tasks if t.status == "deferred")
            if deferred:
                self._messages.append(
                    f"All remaining work completed; {deferred} deferred task(s) left undelivered."
                )
            else:
                self._messages.append("All tasks completed!")
            return

        # Check if deadline reached
        if ps.day >= ps.total_days:
            self._done = True
            self._messages.append(f"Deadline reached on day {ps.day}.")
            return

        # Check if budget exhausted
        if ps.budget_spent >= ps.budget_total:
            self._done = True
            self._messages.append("Budget exhausted.")
            return

        # Check if all available employees are burned out beyond recovery
        available_emps = [e for e in ps.employees if e.available]
        if available_emps and all(
            e.burnout >= self.BURNOUT_COLLAPSE_THRESHOLD for e in available_emps
        ):
            self._done = True
            self._messages.append(
                "Team burnout collapse: all available employees are critically burned out. "
                "Project cannot continue."
            )
            return

        # Check for deadlock: unresolved tasks remain (all_done returned above) but
        # every one of them is blocked. Resolved tasks (done, cancelled, deferred)
        # don't count.
        remaining_tasks = [t for t in ps.tasks if not t.is_resolved]
        workable_tasks = [
            t
            for t in ps.tasks
            if t.status in ("todo", "in_progress") and not self._has_unmet_dependencies(t)
        ]
        available_workers = [e for e in ps.employees if e.available]

        if all(t.status == "blocked" for t in remaining_tasks):
            # All unresolved tasks are blocked — deadlock
            self._done = True
            self._messages.append(
                "Project deadlock: all remaining tasks are blocked with no path to resolution."
            )
            return

        if not workable_tasks and not available_workers:
            # No one can work and nothing can be worked on
            self._done = True
            self._messages.append("Project stalled: no available employees and no workable tasks.")
            return
