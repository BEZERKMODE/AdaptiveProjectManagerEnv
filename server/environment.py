"""
Adaptive Project Manager Environment Implementation.

Simulates software project management under uncertainty. This module holds the
environment class: its tuning constants, episode state, and the reset() /
step() orchestration. The simulation mechanics live in server/engine/, one
mixin per concern.
"""

import random
import warnings
from typing import Any, Dict, List, Optional
from uuid import uuid4

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State

try:
    from ..models import (
        EmployeeState,
        ProjectAction,
        ProjectObservation,
        ProjectState,
        RiskState,
        TaskState,
    )
    from ..tasks import TASK_REGISTRY, validate_scenario
except ImportError:
    from models import (
        EmployeeState,
        ProjectAction,
        ProjectObservation,
        ProjectState,
        RiskState,
        TaskState,
    )
    from tasks import TASK_REGISTRY, validate_scenario

from .engine import (
    AssignmentsMixin,
    BudgetMixin,
    BurnoutMixin,
    ContingencyMixin,
    EventsMixin,
    ObservationMixin,
    RewardsMixin,
    StakeholdersMixin,
    TaskStatusMixin,
    TerminationMixin,
    WorkMixin,
)


class AdaptiveProjectManagerEnv(
    ObservationMixin,
    EventsMixin,
    ContingencyMixin,
    AssignmentsMixin,
    WorkMixin,
    TaskStatusMixin,
    BurnoutMixin,
    BudgetMixin,
    RewardsMixin,
    StakeholdersMixin,
    TerminationMixin,
    Environment,
):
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
