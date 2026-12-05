"""
Data models for the Adaptive Project Manager Environment.

The AdaptiveProjectManagerEnv simulates software project management under uncertainty.
"""

from typing import Annotated, Any, Dict, List, Literal, Optional

from openenv.core.env_server.types import Action, Observation
from pydantic import BaseModel, Field, model_validator

# ============================================================================
# State Models
# ============================================================================

# Task statuses that need no further work: the task was delivered ("done"),
# dropped as the losing buy-vs-build alternative ("cancelled"), cut by the
# agent with defer_low_priority_work ("deferred"), or negotiated out of scope
# with ProjectAction.cut_scope ("dropped", only with the scope_negotiation
# option). Resolved tasks can't be assigned and don't keep the episode running.
#
# Scoring differs: a cancelled task is out of scope (see TaskState.in_scope),
# while deferred and dropped tasks stay in scope and count as undelivered, so
# cutting work trades completion credit for focus.
RESOLVED_TASK_STATUSES = frozenset({"done", "cancelled", "deferred", "dropped"})


class TaskState(BaseModel):
    """State of a single task in the project."""

    id: str = Field(..., description="Unique task identifier")
    name: str = Field(default="", description="Human-readable task name")
    priority: Literal["low", "medium", "high", "critical"] = Field(
        default="medium", description="Task priority level"
    )
    required_skill: str = Field(..., description="Skill required to complete this task")
    original_effort: float = Field(..., description="Estimated effort in person-days")
    remaining_effort: float = Field(..., description="Remaining effort to complete")
    status: Literal[
        "todo", "in_progress", "blocked", "done", "cancelled", "deferred", "dropped"
    ] = Field(
        default="todo",
        description=(
            "Current status. 'blocked' = waiting on unfinished dependencies; "
            "'cancelled' = the buy-vs-build alternative not taken; "
            "'deferred' = dropped by defer_low_priority_work and cannot be restarted; "
            "'dropped' = cut from the scope with cut_scope (scope_negotiation option)"
        ),
    )
    is_critical_path: bool = Field(default=False, description="Whether task is on critical path")
    assigned_employees: List[str] = Field(
        default_factory=list, description="IDs of currently assigned employees"
    )
    mutually_exclusive_with: Optional[str] = Field(
        default=None,
        description="Task ID that this task bypasses/cancels if completed (Buy vs Build)",
    )
    fixed_cost: float = Field(
        default=0.0,
        description="Upfront financial cost required to complete this task (e.g. software licenses)",
    )
    dependencies: List[str] = Field(
        default_factory=list, description="IDs of tasks this depends on"
    )
    deadline_day: Optional[int] = Field(default=None, description="Deadline day (if any)")
    original_priority: Optional[Literal["low", "medium", "high", "critical"]] = Field(
        default=None,
        description=(
            "Priority the scenario defined, before any escalation by the agent; "
            "used for scoring. Defaults to priority when the task is created."
        ),
    )
    original_is_critical_path: Optional[bool] = Field(
        default=None,
        description=(
            "Critical-path flag the scenario defined, before any escalation by the "
            "agent; used for scoring. Defaults to is_critical_path when the task is created."
        ),
    )
    quality: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            "Quality (0-1) of the work that delivered the task, set when it is done with "
            "the quality_tracking option; None otherwise"
        ),
    )

    @model_validator(mode="after")
    def _default_originals(self) -> "TaskState":
        # Record the scenario's own priority and critical flag at creation, so
        # later escalation (reprioritized_tasks) can't change how the task scores.
        if self.original_priority is None:
            self.original_priority = self.priority
        if self.original_is_critical_path is None:
            self.original_is_critical_path = self.is_critical_path
        return self

    @property
    def is_resolved(self) -> bool:
        """True if no further work is expected on this task (see RESOLVED_TASK_STATUSES)."""
        return self.status in RESOLVED_TASK_STATUSES

    @property
    def in_scope(self) -> bool:
        """
        False for cancelled tasks, which drop out of progress and completion totals.

        Deferred and dropped tasks stay in scope: they count against completion
        as undelivered.
        """
        return self.status != "cancelled"


class EmployeeState(BaseModel):
    """State of a single employee."""

    id: str = Field(..., description="Unique employee identifier")
    name: str = Field(default="", description="Human-readable employee name")
    skills: List[str] = Field(default_factory=list, description="List of skills this employee has")
    skill_levels: Dict[str, Annotated[float, Field(ge=0.0, le=1.0)]] = Field(
        default_factory=dict,
        description=(
            "Optional proficiency (0-1) in some of the employee's skills; a skill without a "
            "level counts as 1.0. A skill's credit for a task (1.0 exact, 0.5 related) is "
            "multiplied by its level (tasks/skills.py skill_match)"
        ),
    )
    available: bool = Field(default=True, description="Whether employee is available")
    assigned_task_id: Optional[str] = Field(default=None, description="Currently assigned task ID")
    workload: float = Field(default=0.0, description="Current workload (0-1)")
    burnout: float = Field(default=0.0, description="Current burnout level (0-1)")
    base_productivity: float = Field(
        default=1.0,
        description=(
            "Productivity without today's overtime boost (1.0 for staff, 0.8 for contractors; "
            "timed event penalties are applied on top, not here). Defaults to "
            "productivity_modifier when only that is given."
        ),
    )
    productivity_modifier: float = Field(
        default=1.0,
        description=(
            "Effective productivity multiplier today "
            "(base_productivity x active event penalties x overtime boost)"
        ),
    )
    unavailable_until: Optional[int] = Field(
        default=None, description="First day the employee works again after an absence"
    )
    days_on_current_task: int = Field(
        default=0,
        description="Days spent on current task (0 = just assigned, used for ramp-up cost)",
    )

    @model_validator(mode="after")
    def _default_base_productivity(self) -> "EmployeeState":
        # Configs written before base_productivity existed set only productivity_modifier.
        if (
            "base_productivity" not in self.model_fields_set
            and "productivity_modifier" in self.model_fields_set
        ):
            self.base_productivity = self.productivity_modifier
        return self


class RiskState(BaseModel):
    """
    State of a risk event.

    A risk forecasts what may happen on its ``trigger_day``; the scenario's
    scheduled events linked to it do the damage (tasks/risks.py: an event's
    explicit ``risk_id``, or else the one risk due on the event's day).

    By default risks are deterministic: ``probability`` is not used and
    ``triggered`` turns True on ``trigger_day`` when a scheduled event fires
    that day. With the ``stochastic_risks`` sim_config option, the risk
    happens on ``trigger_day`` with ``probability`` (``triggered`` turns True
    then), and its linked events are skipped if it doesn't.

    ``mitigated`` is set when the agent mitigates the risk
    (ProjectAction.mitigate_risks, with the ``risk_mitigation`` option): its
    linked events then happen with reduced impact, or not at all.
    """

    id: str = Field(..., description="Unique risk identifier")
    name: str = Field(default="", description="Risk description")
    probability: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description=(
            "Probability that the risk happens on its trigger_day (0-1). Only used with "
            "the stochastic_risks sim_config option; otherwise every risk with a "
            "scheduled event happens on its day"
        ),
    )
    impact: str = Field(default="", description="Description of impact")
    triggered: bool = Field(default=False, description="Whether risk has been triggered")
    trigger_day: Optional[int] = Field(default=None, description="Day when risk triggers")
    mitigated: bool = Field(
        default=False,
        description=(
            "Whether the agent has mitigated the risk (risk_mitigation option): its "
            "linked events happen with reduced impact, or not at all"
        ),
    )


class StakeholderState(BaseModel):
    """
    One of a scenario's stakeholders (optional; see ProjectState.stakeholders).

    A stakeholder cares about some tasks, with a weight for each, and judges
    the project by the delivered share of that work (weight x estimated
    effort); their satisfaction moves with it day by day, like the single
    stakeholder's. Stakeholders with different weights pull the project in
    different directions. The project's stakeholder_satisfaction is the
    influence-weighted mean of theirs.
    """

    id: str = Field(..., description="Unique stakeholder identifier")
    name: str = Field(default="", description="Who the stakeholder is (e.g. 'Head of Sales')")
    influence: float = Field(
        default=1.0,
        gt=0.0,
        description="Weight of this stakeholder in the project's stakeholder_satisfaction",
    )
    tasks: Dict[str, Annotated[float, Field(gt=0.0)]] = Field(
        ...,
        description=(
            "Task id -> how much the stakeholder cares about it (> 0); tasks not listed "
            "don't count for them"
        ),
    )
    satisfaction: float = Field(
        default=1.0, ge=0.0, le=1.0, description="This stakeholder's satisfaction (0-1)"
    )


class ProjectState(BaseModel):
    """Complete project state."""

    day: int = Field(default=0, description="Last working day completed (0 before the first step)")
    total_days: int = Field(
        default=30, description="Working days allowed; the episode lasts at most this many steps"
    )
    budget_total: float = Field(
        default=100000.0, description="Total project budget, including any emergency funding"
    )
    budget_original: Optional[float] = Field(
        default=None,
        description=(
            "Budget the scenario started with, before emergency funding; the budget "
            "score is measured against it. Defaults to budget_total when not given."
        ),
    )
    budget_spent: float = Field(default=0.0, description="Budget spent so far")
    tasks: List[TaskState] = Field(default_factory=list, description="All project tasks")
    employees: List[EmployeeState] = Field(default_factory=list, description="All employees")
    risks: List[RiskState] = Field(default_factory=list, description="All risks")
    completed_tasks: List[str] = Field(default_factory=list, description="IDs of completed tasks")
    overtime_active: bool = Field(default=False, description="Whether overtime is currently active")
    contractor_hired: bool = Field(default=False, description="Whether a contractor has been hired")
    contractor_arrival_day: Optional[int] = Field(
        default=None,
        description=(
            "Day a hired contractor starts working, while they haven't arrived yet "
            "(contractor_lead_time option); None otherwise"
        ),
    )
    contractor_released: bool = Field(
        default=False,
        description="Whether the agent let the contractor go (contractor_release option)",
    )
    low_priority_deferred: bool = Field(
        default=False, description="Whether low priority work is deferred"
    )
    emergency_funding_used: bool = Field(
        default=False, description="Whether the one-time emergency funding has been granted"
    )
    stakeholder_satisfaction: float = Field(
        default=1.0,
        description=(
            "Stakeholder satisfaction (0-1); with several stakeholders, the "
            "influence-weighted mean of theirs"
        ),
    )
    stakeholders: List[StakeholderState] = Field(
        default_factory=list,
        description=(
            "The scenario's stakeholders, if it defines several (optional); empty means "
            "one implicit stakeholder who tracks the critical path"
        ),
    )
    reprioritizations_used: int = Field(
        default=0, description="Tasks escalated to critical so far this episode"
    )
    task_id: str = Field(default="", description="Current task/scenario ID")
    quality_score: Optional[float] = Field(
        default=None,
        description=(
            "Share of the delivered effort that shipped without an escaped bug, set at "
            "release (the episode's end) with the quality_tracking option; the grader then "
            "includes it in the final score. None otherwise"
        ),
    )
    escaped_bugs: List[str] = Field(
        default_factory=list,
        description="IDs of done tasks that escaped a bug at release (quality_tracking)",
    )
    settled_days: int = Field(
        default=0,
        description=(
            "Days after `day` up to the deadline that were settled with no progress because "
            "a failure ended the episode early; the grader treats the project as ending on "
            "day + settled_days"
        ),
    )

    @model_validator(mode="after")
    def _default_budget_original(self) -> "ProjectState":
        if self.budget_original is None:
            self.budget_original = self.budget_total
        return self


# ============================================================================
# Action Models
# ============================================================================


class Assignment(BaseModel):
    """A single employee-to-task assignment."""

    employee_id: str = Field(..., description="ID of the employee to assign")
    task_id: str = Field(..., description="ID of the task to assign to")


class ProjectAction(Action):
    """Action for the Adaptive Project Manager environment."""

    assignments: List[Assignment] = Field(
        default_factory=list, description="List of employee-task assignments"
    )
    reprioritized_tasks: List[str] = Field(
        default_factory=list, description="List of task IDs to reprioritize to critical"
    )
    contingency_action: Literal[
        "none",
        "request_overtime",
        "hire_contractor",
        "defer_low_priority_work",
        "request_emergency_funding",
    ] = Field(default="none", description="Contingency action to take")
    rest: List[str] = Field(
        default_factory=list,
        description=(
            "IDs of employees to give today off: they don't work today (assignments for "
            "them are rejected; they keep their current task and are still paid) and recover "
            "more burnout than an idle day"
        ),
    )
    release_contractor: bool = Field(
        default=False,
        description=(
            "Let the hired contractor go today: their daily cost stops and they leave their "
            "task. Only accepted when the scenario enables the contractor_release option; "
            "otherwise the request is refused (reported in the message) at no cost"
        ),
    )
    cut_scope: List[str] = Field(
        default_factory=list,
        description=(
            "IDs of tasks to negotiate out of the project's scope today, at a stakeholder "
            "satisfaction cost scaled by priority; work already done on a task is delivered "
            "(a split) and only the rest costs. Cut tasks count as undelivered. Only accepted "
            "when the scenario enables the scope_negotiation option; otherwise every request "
            "is refused (reported in the message) at no cost"
        ),
    )
    mitigate_risks: List[str] = Field(
        default_factory=list,
        description=(
            "IDs of risks to mitigate today, each at a budget cost, before their trigger_day. "
            "Only accepted when the scenario enables the risk_mitigation option; otherwise "
            "every request is refused (reported in the message) at no cost"
        ),
    )


# ============================================================================
# Observation Model
# ============================================================================


class ProjectObservation(Observation):
    """Observation from the Adaptive Project Manager environment."""

    day: int = Field(default=0, description="Last working day completed (0 before the first step)")
    days_remaining: int = Field(
        default=30, description="Working days left before the deadline (total_days - day)"
    )
    budget_remaining: float = Field(default=100000.0, description="Remaining budget")
    project_completion: float = Field(
        default=0.0, description="Project completion percentage (0-1)"
    )
    blocked_tasks: int = Field(default=0, description="Number of blocked tasks")
    overdue_tasks: int = Field(default=0, description="Number of overdue tasks")
    average_burnout: float = Field(default=0.0, description="Average team burnout (0-1)")
    tasks: List[TaskState] = Field(default_factory=list, description="All task states")
    employees: List[EmployeeState] = Field(default_factory=list, description="All employee states")
    risks: List[RiskState] = Field(default_factory=list, description="All risk states")
    stakeholders: List[StakeholderState] = Field(
        default_factory=list,
        description=(
            "The scenario's stakeholders and their satisfaction, if it defines several; "
            "empty otherwise"
        ),
    )
    message: str = Field(default="", description="Status message about recent events")
    critical_path_progress: float = Field(default=0.0, description="Critical path completion (0-1)")
    # Final score field - populated when episode ends (workaround for OpenEnv metadata serialization)
    final_score: Optional[float] = Field(
        default=None, description="Final graded score (0-1) when episode ends"
    )
    raw_reward: float = Field(
        default=0.0,
        description="This step's reward before scaling (reward = scaled raw_reward); 0 on reset",
    )
    reward_breakdown: Dict[str, float] = Field(
        default_factory=dict,
        description=(
            "raw_reward split into its components (completion, unblock, critical_path_bonus, "
            "skill_match, time_cost, overdue, burnout, reassignment; penalties are negative). "
            "The components sum to raw_reward"
        ),
    )
    # Top-level, like final_score, so it survives OpenEnv's HTTP serializer.
    settlement: Optional[Dict[str, Any]] = Field(
        default=None,
        description=(
            "Set when a failure (budget_exhausted, burnout_collapse, deadlock, stall) ended "
            "the episode before its deadline: the remaining days were settled with no "
            "progress before grading. Keys: reason, days, cost, satisfaction_before, "
            "satisfaction_after"
        ),
    )
    # Top-level, like final_score, so it survives OpenEnv's HTTP serializer.
    quality: Optional[Dict[str, Any]] = Field(
        default=None,
        description=(
            "With the quality_tracking option: work_quality (effort-weighted quality of the "
            "work delivered so far, None before any), and on the final observation also "
            "escaped_bugs, quality_score and quality_weight. None when the option is off"
        ),
    )
    # Top-level for the same reason as final_score: OpenEnv's HTTP serializer
    # drops metadata, and results must say which scoring rules produced them.
    scoring_version: Optional[str] = Field(
        default=None,
        description="Version of the reward and grading rules (graders.SCORING_VERSION)",
    )
