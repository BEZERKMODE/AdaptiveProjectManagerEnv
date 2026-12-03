"""
Adaptive Project Manager Environment Implementation.

Simulates software project management under uncertainty. This module holds the
environment class: its tuning constants, episode state, and the reset() /
step() orchestration. The simulation mechanics live in server/engine/, one
mixin per concern.
"""

import asyncio
import logging
import random
import warnings
from typing import Any, Dict, List, Optional, Set
from uuid import uuid4

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State

from ..models import (
    EmployeeState,
    ProjectAction,
    ProjectObservation,
    ProjectState,
    RiskState,
    StakeholderState,
    TaskState,
)
from ..tasks import TASK_REGISTRY, UnknownTaskError, is_seeded, validate_scenario
from ..tasks.sim_config import SimConfig
from ..tasks.skills import DEFAULT_CONTRACTOR_SKILLS
from .engine import (
    AssignmentsMixin,
    BudgetMixin,
    BurnoutMixin,
    ContingencyMixin,
    EventsMixin,
    ObservationMixin,
    QualityMixin,
    RewardsMixin,
    ScopeMixin,
    StakeholdersMixin,
    TaskStatusMixin,
    TerminationMixin,
    WorkMixin,
)
from .engine.base import stream_rng
from .engine.stakeholders import aggregate_satisfaction
from .structured_log import log_event

logger = logging.getLogger(__name__)

# Default tuning values; the class constants below alias them.
_DEFAULTS = SimConfig()


class EpisodeNotStartedError(RuntimeError):
    """step() (or get_project_state()) was called before reset().

    A RuntimeError, so existing callers keep working; the server turns it into
    a 409 response instead of a 500. Over HTTP this is what POST /step without
    a session always hits: OpenEnv builds a fresh environment per request.
    """

    def __init__(self) -> None:
        super().__init__("Environment not initialized. Call reset() first.")


class AdaptiveProjectManagerEnv(
    ObservationMixin,
    EventsMixin,
    ContingencyMixin,
    AssignmentsMixin,
    ScopeMixin,
    WorkMixin,
    QualityMixin,
    TaskStatusMixin,
    BurnoutMixin,
    BudgetMixin,
    RewardsMixin,
    StakeholdersMixin,
    TerminationMixin,
    Environment[ProjectAction, ProjectObservation, State],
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

    # --- Tuning constants ---
    # Each is an alias of a SimConfig field (tasks/sim_config.py), with the
    # field's default value: BURNOUT_WORK_RATE is SimConfig.burnout_work_rate.
    # The engine mixins read them through ``self``, so a value set on the
    # class (or an instance) applies everywhere. A scenario's optional
    # "sim_config" overrides them on the instance for its episodes (see
    # _apply_sim_config). tests/test_sim_config.py checks that every SimConfig
    # field has its constant here.

    # Burnout mechanics
    BURNOUT_WORK_RATE = _DEFAULTS.burnout_work_rate
    BURNOUT_RECOVERY_RATE = _DEFAULTS.burnout_recovery_rate
    BURNOUT_OVERTIME_RATE = _DEFAULTS.burnout_overtime_rate
    BURNOUT_PRODUCTIVITY_THRESHOLD = _DEFAULTS.burnout_productivity_threshold
    BURNOUT_PRODUCTIVITY_PENALTY = _DEFAULTS.burnout_productivity_penalty
    BURNOUT_COLLAPSE_THRESHOLD = _DEFAULTS.burnout_collapse_threshold
    REST_RECOVERY_RATE = _DEFAULTS.rest_recovery_rate

    # Productivity mechanics
    COORDINATION_OVERHEAD = _DEFAULTS.coordination_overhead
    OVERTIME_PRODUCTIVITY_BOOST = _DEFAULTS.overtime_productivity_boost
    OVERTIME_PRODUCTIVITY_CAP = _DEFAULTS.overtime_productivity_cap
    CONTRACTOR_PRODUCTIVITY = _DEFAULTS.contractor_productivity
    RAMP_UP_PENALTY = _DEFAULTS.ramp_up_penalty
    EFFORT_UNCERTAINTY_MIN = _DEFAULTS.effort_uncertainty_min
    EFFORT_UNCERTAINTY_MAX = _DEFAULTS.effort_uncertainty_max

    # Reward shaping
    REWARD_CRITICAL_TASK = _DEFAULTS.reward_critical_task
    REWARD_NORMAL_TASK = _DEFAULTS.reward_normal_task
    REWARD_UNBLOCK = _DEFAULTS.reward_unblock
    REWARD_CRITICAL_PATH_BONUS = _DEFAULTS.reward_critical_path_bonus
    REWARD_SKILL_MATCH = _DEFAULTS.reward_skill_match
    PENALTY_TIME_COST = _DEFAULTS.penalty_time_cost
    PENALTY_OVERDUE_CRITICAL = _DEFAULTS.penalty_overdue_critical
    PENALTY_BURNOUT_THRESHOLD = _DEFAULTS.penalty_burnout_threshold
    PENALTY_BURNOUT_MULTIPLIER = _DEFAULTS.penalty_burnout_multiplier
    PENALTY_REASSIGNMENT = _DEFAULTS.penalty_reassignment
    # reward = clip(raw / REWARD_NORMALIZE_FACTOR, -1, 1). Chosen from the raw
    # reward distribution (scripts/reward_distribution.py): over 6,810 steps of
    # heuristic, idle and random rollouts the raw reward ranged from -6.5 to
    # +35.6, and /10 saturated 5% of steps (15% of the heuristic's, i.e.
    # exactly its big unblocking completions). /40 saturates none and keeps
    # the scaling linear, so returns stay proportional to the raw reward; the
    # clip only guards states no measured rollout reached.
    REWARD_NORMALIZE_FACTOR = _DEFAULTS.reward_normalize_factor
    # Paid on the final step: REWARD_TERMINAL_SCORE x final score (raw units),
    # i.e. 20 x final score after scaling. Chosen so that the return follows
    # the final score (see docs/Reward_Design.md, "Terminal Reward").
    REWARD_TERMINAL_SCORE = _DEFAULTS.reward_terminal_score

    # Technical debt mechanics (scenarios that set technical_debt)
    TECHNICAL_DEBT = _DEFAULTS.technical_debt
    TECH_DEBT_QUALITY_THRESHOLD = _DEFAULTS.tech_debt_quality_threshold
    TECH_DEBT_OVERTIME_PENALTY = _DEFAULTS.tech_debt_overtime_penalty
    TECH_DEBT_BUG_EFFORT_RATIO = _DEFAULTS.tech_debt_bug_effort_ratio
    TECH_DEBT_MIN_DELAY = _DEFAULTS.tech_debt_min_delay
    TECH_DEBT_MAX_DELAY = _DEFAULTS.tech_debt_max_delay

    # Emergency funding (one-time per episode)
    EMERGENCY_FUNDING_AMOUNT = _DEFAULTS.emergency_funding_amount
    EMERGENCY_FUNDING_SATISFACTION_COST = _DEFAULTS.emergency_funding_satisfaction_cost

    # Escalation: tasks the agent may raise to critical per episode
    MAX_REPRIORITIZATIONS = _DEFAULTS.max_reprioritizations

    # Scheduled-event effects
    BURNOUT_CHECK_DEFAULT_DURATION = _DEFAULTS.burnout_check_default_duration

    # Optional mechanics, off by default (see SimConfig)
    STOCHASTIC_RISKS = _DEFAULTS.stochastic_risks
    RISK_MITIGATION = _DEFAULTS.risk_mitigation
    RISK_MITIGATION_COST = _DEFAULTS.risk_mitigation_cost
    RISK_MITIGATION_IMPACT = _DEFAULTS.risk_mitigation_impact
    SKILL_PRACTICE = _DEFAULTS.skill_practice
    SKILL_PRACTICE_RATE = _DEFAULTS.skill_practice_rate
    SKILL_PRACTICE_CAP = _DEFAULTS.skill_practice_cap
    CONTRACTOR_LEAD_TIME = _DEFAULTS.contractor_lead_time
    CONTRACTOR_RELEASE = _DEFAULTS.contractor_release
    COMMUNICATION_OVERHEAD = _DEFAULTS.communication_overhead
    SCOPE_NEGOTIATION = _DEFAULTS.scope_negotiation
    SCOPE_CUT_SATISFACTION_COST = _DEFAULTS.scope_cut_satisfaction_cost
    QUALITY_TRACKING = _DEFAULTS.quality_tracking
    QUALITY_OVERTIME_FACTOR = _DEFAULTS.quality_overtime_factor
    QUALITY_BURNOUT_FACTOR = _DEFAULTS.quality_burnout_factor
    QUALITY_PAIR_BONUS = _DEFAULTS.quality_pair_bonus
    QUALITY_BUG_RATE = _DEFAULTS.quality_bug_rate
    PARTIAL_OBSERVABILITY = _DEFAULTS.partial_observability
    OBSERVATION_NOISE = _DEFAULTS.observation_noise
    WEEKENDS = _DEFAULTS.weekends
    WEEKEND_DAYS = _DEFAULTS.weekend_days
    WEEKEND_COST_SHARE = _DEFAULTS.weekend_cost_share

    # --- Other constants (not tunable per scenario) ---
    # Default contractor skills; a scenario can override them with "contractor_skills"
    CONTRACTOR_SKILLS = DEFAULT_CONTRACTOR_SKILLS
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
        "terminal_score",
    )

    def __init__(self) -> None:
        """Initialize the environment."""
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._project_state: Optional[ProjectState] = None
        self._task_config: Dict[str, Any] = {}
        # One random stream per mechanic; reset() seeds them from the scenario,
        # so these placeholders are never drawn from (step() needs a reset()).
        self._effort_rng: random.Random = random.Random()
        self._tech_debt_rng: random.Random = random.Random()
        self._risk_rng: random.Random = random.Random()
        # Whether each risk happened, once drawn on its trigger_day (stochastic risks)
        self._risk_outcomes: Dict[str, bool] = {}
        self._previous_assignments: Dict[str, str] = {}  # employee_id -> task_id
        self._messages: List[str] = []
        self._cumulative_reward: float = 0.0
        self._done: bool = False
        self._settlement: Optional[Dict[str, Any]] = None
        self._pending_bugs: List[Dict[str, Any]] = []  # Scheduled bug tasks from tech debt
        # Temporary productivity penalties: {"employee_id", "factor", "until_day"}
        self._productivity_penalties: List[Dict[str, Any]] = []
        # Employees given today off with ProjectAction.rest
        self._resting: Set[str] = set()
        # Effort worked on each task so far (scope cuts report the delivered share)
        self._work_done: Dict[str, float] = {}
        # Task id -> [quality x work, work] so far (quality_tracking option)
        self._quality_work: Dict[str, List[float]] = {}
        # Task id -> factor its observed effort is shown at (partial_observability)
        self._effort_noise: Dict[str, float] = {}
        # Constants the current scenario's sim_config set on this instance
        self._sim_config_overrides: Dict[str, Any] = {}

    @property
    def sim_config(self) -> SimConfig:
        """The tuning values in effect (class constants plus scenario overrides)."""
        return SimConfig.model_construct(
            **{
                field: getattr(self, SimConfig.constant_name(field))
                for field in SimConfig.model_fields
            }
        )

    def _apply_sim_config(self, sim_config: Optional[Dict[str, Any]]) -> None:
        """
        Apply a scenario's sim_config overrides for this instance's episodes.

        Each overridden field is set as an instance attribute, shadowing the
        class constant the engine reads; fields the scenario leaves out keep
        following the class constant. The previous scenario's overrides are
        removed first.
        """
        for name in self._sim_config_overrides:
            self.__dict__.pop(name, None)
        self._sim_config_overrides = {
            SimConfig.constant_name(field): value
            for field, value in SimConfig.overrides(sim_config).items()
        }
        for name, value in self._sim_config_overrides.items():
            setattr(self, name, value)

    def reset(
        self,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        task_id: str = "easy",
        **kwargs: Any,
    ) -> ProjectObservation:
        """
        Reset the environment with a specific task.

        Args:
            seed: For a generated scenario ("generated", "generated_easy", ...;
                tasks/generator.py), which scenario to generate (0 if None):
                the same seed gives the same project and, for the same
                actions, the same trajectory. A fixed scenario uses its own
                seed, so passing one has no effect and emits a UserWarning.
            episode_id: Episode identifier (ignored, we generate our own)
            task_id: Task identifier (a key of TASK_REGISTRY: "easy", "medium",
                "hard", "generated", ... or an alias)
            **kwargs: Additional arguments (ignored)

        Returns:
            Initial ProjectObservation

        Raises:
            UnknownTaskError: If the task is unknown (a ValueError).
            ValueError: If the scenario config is invalid.
        """
        # Normalize task_id (over HTTP it can be any JSON value, not just a str)
        if not isinstance(task_id, str):
            raise UnknownTaskError(task_id)
        task_id_normalized = task_id.lower().strip()

        # Get task configuration
        if task_id_normalized not in TASK_REGISTRY:
            raise UnknownTaskError(task_id)

        loader = TASK_REGISTRY[task_id_normalized]
        if is_seeded(loader):
            # A generated scenario: the seed picks the project (0 by default)
            self._task_config = loader(seed=seed)
        else:
            if seed is not None:
                warnings.warn(
                    f"reset(seed={seed}) is ignored: each scenario uses its own fixed seed.",
                    UserWarning,
                    stacklevel=2,
                )
            self._task_config = loader()
        validate_scenario(self._task_config, contractor_skills=self.CONTRACTOR_SKILLS)
        self._apply_sim_config(self._task_config.get("sim_config"))

        # One random stream per mechanic, derived from the scenario seed, so a
        # draw in one mechanic never shifts another's numbers
        seed = self._task_config["seed"]
        self._effort_rng = stream_rng(seed, "effort")
        self._tech_debt_rng = stream_rng(seed, "tech_debt")
        self._risk_rng = stream_rng(seed, "risks")

        # Reset state
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._previous_assignments = {}
        self._messages = []
        self._cumulative_reward = 0.0
        self._done = False
        self._settlement = None
        self._pending_bugs = []
        self._productivity_penalties = []
        self._risk_outcomes = {}
        self._resting = set()
        self._work_done = {}
        self._quality_work = {}
        self._effort_noise = {}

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
            stakeholders=[
                StakeholderState(**s.model_dump())
                if isinstance(s, StakeholderState)
                else StakeholderState(**s)
                for s in self._task_config.get("stakeholders", [])
            ],
            task_id=task_id_normalized,
        )
        if self._project_state.stakeholders:
            self._project_state.stakeholder_satisfaction = aggregate_satisfaction(
                self._project_state.stakeholders
            )

        self._refresh_productivity_modifiers()
        self._sync_blocked_statuses()

        # Initial message
        self._messages = [
            f"Project '{self._task_config['name']}' started. "
            f"{self._project_state.total_days} working days until the deadline."
        ]

        log_event(
            logger,
            logging.INFO,
            "reset",
            episode_id=self._state.episode_id,
            task_id=task_id_normalized,
            total_days=self._project_state.total_days,
            tasks=len(self._project_state.tasks),
            employees=len(self._project_state.employees),
        )
        return self._create_observation()

    # The server awaits these when they are overridden. Running the sync
    # methods with asyncio.to_thread keeps the event loop free and, unlike
    # OpenEnv's executors, carries the request's context (its request id, see
    # structured_log) into the thread, so the reset/step log lines have it.
    async def reset_async(
        self,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        task_id: str = "easy",
        **kwargs: Any,
    ) -> ProjectObservation:
        """reset() in a worker thread that inherits the caller's context."""
        return await asyncio.to_thread(
            self.reset, seed=seed, episode_id=episode_id, task_id=task_id, **kwargs
        )

    async def step_async(self, action: ProjectAction) -> ProjectObservation:  # type: ignore[override]
        """step() in a worker thread that inherits the caller's context."""
        return await asyncio.to_thread(self.step, action)

    # Narrower than Environment.step(action, timeout_s=None, **kwargs) on purpose:
    # OpenEnv's server passes step() only the keyword arguments it declares.
    def step(self, action: ProjectAction) -> ProjectObservation:  # type: ignore[override]
        """
        Execute one step (one project day).

        Args:
            action: ProjectAction with assignments and contingency actions

        Returns:
            ProjectObservation with updated state
        """
        if self._project_state is None:
            raise EpisodeNotStartedError()

        if self._done:
            return self._create_observation()

        self._state.step_count += 1
        self._messages = []
        self._resting = set()

        # Store previous assignments for reassignment penalty
        prev_assignments = {e.id: e.assigned_task_id for e in self._project_state.employees}

        # 0. Start the next working day (day 1 on the first step); its events
        # trigger before any work is done
        self._project_state.day += 1

        # 0.5 Process any pending bug tasks from technical debt
        self._process_pending_bugs()

        # 0.6 A contractor hired with a lead time starts today if due
        self._contractor_arrives()

        # 0.75 Let timed productivity penalties from earlier events wear off
        self._expire_productivity_penalties()

        # 1. Process scheduled events for this day (weekends too)
        self._process_scheduled_events()

        # 1.25 A weekend day (weekends option) is not worked
        weekend = self._is_weekend()
        if weekend:
            self._messages.append(
                f"Weekend (day {self._project_state.day}): no work today; the team rests"
            )

        # 1.5 Days off: rested employees don't work today
        self._process_rest(action.rest)

        # 1.75 Let the contractor go (only with the contractor_release option)
        self._process_release(action.release_contractor)

        # 2. Apply contingency actions. Overtime only lasts for the day it is
        # requested, so clear yesterday's before today's contingency runs.
        self._project_state.overtime_active = False
        self._apply_contingency(action.contingency_action)
        self._refresh_productivity_modifiers()

        # 2.5 Mitigate risks (only with the risk_mitigation option)
        self._process_mitigations(action.mitigate_risks)

        # 2.75 Negotiate tasks out of the scope (only with the scope_negotiation
        # option), before assignments so freed employees can move today
        self._process_scope_cuts(action.cut_scope)

        # 3. Process task reprioritization
        self._process_reprioritization(action.reprioritized_tasks)

        # 4. Process assignments
        accepted_assignments = self._process_assignments(action.assignments)

        # 5. Progress work on tasks (none on a weekend; tasks added by today's
        # events still get their blocked status)
        newly_completed: List[str]
        if weekend:
            newly_completed, newly_unblocked = [], self._sync_blocked_statuses()
        else:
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

        # 9. Update stakeholder satisfaction
        self._update_stakeholder_satisfaction()

        # 10. Check termination
        self._check_termination()

        # 10.5 With quality tracking, the finished project is released: bugs
        # escape from low-quality work before grading
        if self._done and self.QUALITY_TRACKING:
            self._release()

        # 11. The final step also pays the terminal reward (see _terminal_reward)
        terminal = self._terminal_reward() if self._done else 0.0
        reward_breakdown["terminal_score"] = terminal
        raw_reward += terminal
        reward = self._scale_reward(raw_reward, terminal=terminal)
        self._cumulative_reward += reward

        observation = self._create_observation(
            reward=reward, raw_reward=raw_reward, reward_breakdown=reward_breakdown
        )
        # Scalars only at INFO; the action (not the observation) at DEBUG
        log_event(
            logger,
            logging.INFO,
            "step",
            episode_id=self._state.episode_id,
            step=self._state.step_count,
            day=self._project_state.day,
            reward=reward,
            done=observation.done,
            final_score=observation.final_score,
        )
        log_event(
            logger,
            logging.DEBUG,
            "action",
            episode_id=self._state.episode_id,
            step=self._state.step_count,
            action=action.model_dump_json(),
        )
        return observation

    @property
    def state(self) -> State:
        """Get the current environment state."""
        return self._state

    def get_project_state(self) -> ProjectState:
        """Get the full project state for grading."""
        if self._project_state is None:
            raise EpisodeNotStartedError()
        return self._project_state
