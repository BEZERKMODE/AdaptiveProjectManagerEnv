"""Shared state declaration for the simulation engine mixins."""

import hashlib
import random
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Set, Tuple, TypeVar

from ...models import EmployeeState, ProjectState, TaskState

_Item = TypeVar("_Item", TaskState, EmployeeState)


def index_by_id(items: Iterable[_Item]) -> Dict[str, _Item]:
    """
    Map each item's id to the item.

    If an id repeats, the first item wins, as with a linear search. The
    index is a snapshot: rebuild it after tasks or employees are added.
    """
    index: Dict[str, _Item] = {}
    for item in items:
        index.setdefault(item.id, item)
    return index


def stream_rng(seed: int, stream: str) -> random.Random:
    """
    An independent random stream for one mechanic, derived from the scenario seed.

    Each mechanic that draws random numbers has its own stream, so a draw
    added to one mechanic never shifts another's numbers. The stream's seed
    is the SHA-256 of "<seed>:<stream>": stable across runs, platforms and
    Python versions (unlike hash(), which is salted per process).
    """
    digest = hashlib.sha256(f"{seed}:{stream}".encode()).digest()
    return random.Random(int.from_bytes(digest, "big"))


class EngineState:
    """
    The episode state every engine mixin works on.

    AdaptiveProjectManagerEnv (server/environment.py) initializes these
    attributes and defines the tuning constants (BURNOUT_WORK_RATE, ...; the
    SimConfig fields, tasks/sim_config.py) the mixins read through ``self``,
    so a constant overridden on the class or an instance (as a scenario's
    sim_config does) applies everywhere. The annotations here only document the
    shared state and let the type checker see it; they assign nothing.
    """

    _project_state: Optional[ProjectState]
    _task_config: Dict[str, Any]
    # Random streams, one per mechanic (see stream_rng); reset() seeds them
    _effort_rng: random.Random  # Effort uncertainty when a task starts
    _tech_debt_rng: random.Random  # Delay before a tech-debt bug appears
    _risk_rng: random.Random  # Whether a risk happens (stochastic risks)
    # Risk id -> whether it happened, drawn on its trigger_day (stochastic risks)
    _risk_outcomes: Dict[str, bool]
    _messages: List[str]
    _cumulative_reward: float
    _done: bool
    # How a failed episode's remaining days were settled (TerminationMixin);
    # None until a failure ends the episode
    _settlement: Optional[Dict[str, Any]]
    # Scheduled bug tasks from technical debt: {"trigger_day", "task"}
    _pending_bugs: List[Dict[str, Any]]
    # Temporary productivity penalties: {"employee_id", "factor", "until_day"}
    _productivity_penalties: List[Dict[str, Any]]
    # Employees given today off with ProjectAction.rest (BurnoutMixin)
    _resting: Set[str]
    # Task id -> effort worked on it so far (WorkMixin; used by scope cuts)
    _work_done: Dict[str, float]
    # Task id -> [sum of daily quality x work, sum of work] (QualityMixin)
    _quality_work: Dict[str, List[float]]
    # Task id -> factor its effort is observed at (partial observability)
    _effort_noise: Dict[str, float]

    # Tuning constants (SimConfig fields), set on AdaptiveProjectManagerEnv
    BURNOUT_WORK_RATE: float
    BURNOUT_RECOVERY_RATE: float
    BURNOUT_OVERTIME_RATE: float
    BURNOUT_PRODUCTIVITY_THRESHOLD: float
    BURNOUT_PRODUCTIVITY_PENALTY: float
    BURNOUT_COLLAPSE_THRESHOLD: float
    REST_RECOVERY_RATE: float
    COORDINATION_OVERHEAD: float
    OVERTIME_PRODUCTIVITY_BOOST: float
    OVERTIME_PRODUCTIVITY_CAP: float
    CONTRACTOR_PRODUCTIVITY: float
    RAMP_UP_PENALTY: float
    EFFORT_UNCERTAINTY_MIN: float
    EFFORT_UNCERTAINTY_MAX: float
    REWARD_CRITICAL_TASK: float
    REWARD_NORMAL_TASK: float
    REWARD_UNBLOCK: float
    REWARD_CRITICAL_PATH_BONUS: float
    REWARD_SKILL_MATCH: float
    PENALTY_TIME_COST: float
    PENALTY_OVERDUE_CRITICAL: float
    PENALTY_BURNOUT_THRESHOLD: float
    PENALTY_BURNOUT_MULTIPLIER: float
    PENALTY_REASSIGNMENT: float
    REWARD_NORMALIZE_FACTOR: float
    REWARD_TERMINAL_SCORE: float
    TECHNICAL_DEBT: bool
    TECH_DEBT_QUALITY_THRESHOLD: float
    TECH_DEBT_OVERTIME_PENALTY: float
    TECH_DEBT_BUG_EFFORT_RATIO: float
    TECH_DEBT_MIN_DELAY: int
    TECH_DEBT_MAX_DELAY: int
    EMERGENCY_FUNDING_AMOUNT: float
    EMERGENCY_FUNDING_SATISFACTION_COST: float
    MAX_REPRIORITIZATIONS: int
    BURNOUT_CHECK_DEFAULT_DURATION: int
    STOCHASTIC_RISKS: bool
    RISK_MITIGATION: bool
    RISK_MITIGATION_COST: float
    RISK_MITIGATION_IMPACT: float
    SKILL_PRACTICE: bool
    SKILL_PRACTICE_RATE: float
    SKILL_PRACTICE_CAP: float
    CONTRACTOR_LEAD_TIME: int
    CONTRACTOR_RELEASE: bool
    COMMUNICATION_OVERHEAD: float
    SCOPE_NEGOTIATION: bool
    SCOPE_CUT_SATISFACTION_COST: float
    QUALITY_TRACKING: bool
    QUALITY_OVERTIME_FACTOR: float
    QUALITY_BURNOUT_FACTOR: float
    QUALITY_PAIR_BONUS: float
    QUALITY_BUG_RATE: float
    PARTIAL_OBSERVABILITY: bool
    OBSERVATION_NOISE: float
    WEEKENDS: bool
    WEEKEND_DAYS: List[int]
    WEEKEND_COST_SHARE: float
    # Other constants
    CONTRACTOR_SKILLS: Tuple[str, ...]
    REWARD_COMPONENTS: Tuple[str, ...]

    if TYPE_CHECKING:
        # Defined by TaskStatusMixin and called from other mixins. Declared
        # for the type checker only, so nothing here shadows the real methods.
        def _is_overdue(self, task: TaskState) -> bool: ...

        def _has_unmet_dependencies(
            self, task: TaskState, tasks_by_id: Optional[Dict[str, TaskState]] = None
        ) -> bool: ...

        def _sync_blocked_statuses(self) -> List[str]: ...

        # Defined by ObservationMixin; used by RewardsMixin for the terminal reward.
        def _grade(self) -> float: ...

        # Defined by QualityMixin; called by WorkMixin.
        def _record_quality(
            self, task: TaskState, work: float, employees_by_id: Dict[str, EmployeeState]
        ) -> None: ...

        def _finish_quality(self, task: TaskState) -> None: ...

        # Defined by StakeholdersMixin; used for satisfaction costs elsewhere.
        def _lower_satisfaction(self, amount: float, task_id: Optional[str] = None) -> None: ...

    @property
    def _project(self) -> ProjectState:
        """The current episode's project state; the engine only runs after reset()."""
        project = self._project_state
        if project is None:
            raise RuntimeError("Environment not initialized. Call reset() first.")
        return project

    def _is_weekend(self, day: Optional[int] = None) -> bool:
        """
        Whether ``day`` (default: today) is a weekend day, not worked (WEEKENDS only).

        Project day d is day ((d - 1) mod 7) + 1 of its week, so day 1 starts
        the first week; it is a weekend day if that is in WEEKEND_DAYS.
        """
        if not self.WEEKENDS:
            return False
        if day is None:
            day = self._project.day
        return (day - 1) % 7 + 1 in self.WEEKEND_DAYS

    def _working_days(self, day: int) -> int:
        """Working (non-weekend) days among project days 1 .. day."""
        return sum(1 for d in range(1, day + 1) if not self._is_weekend(d))

    def _observed_effort_factor(self, task_id: str) -> float:
        """
        The factor a task's effort is shown at in observations and messages.

        1.0 unless PARTIAL_OBSERVABILITY is on. Then it is drawn once per task
        (and kept for the episode) from [1 - OBSERVATION_NOISE, 1 +
        OBSERVATION_NOISE], from the task's own random stream
        ("effort_estimate:<task id>", seeded from the scenario seed), so it
        doesn't depend on when the task appears or on any other draw. The
        same factor scales the task's original and remaining effort, so the
        estimate is consistent from day to day, and the true values can't be
        recovered from it.
        """
        if not self.PARTIAL_OBSERVABILITY:
            return 1.0
        factor = self._effort_noise.get(task_id)
        if factor is None:
            noise = self.OBSERVATION_NOISE
            rng = stream_rng(self._task_config["seed"], f"effort_estimate:{task_id}")
            factor = rng.uniform(1.0 - noise, 1.0 + noise)
            self._effort_noise[task_id] = factor
        return factor

    def _tasks_by_id(self) -> Dict[str, TaskState]:
        """Index of the current tasks by id (see index_by_id)."""
        return index_by_id(self._project.tasks)

    def _employees_by_id(self) -> Dict[str, EmployeeState]:
        """Index of the current employees by id (see index_by_id)."""
        return index_by_id(self._project.employees)
