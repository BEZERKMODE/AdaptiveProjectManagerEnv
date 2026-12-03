"""
Gymnasium wrapper for reinforcement-learning libraries (plan #114).

ProjectManagerGymEnv plays the in-process AdaptiveProjectManagerEnv behind a
standard ``gymnasium.Env`` interface: fixed-size array observations, a
``MultiDiscrete`` action, and ``action_masks()`` for sb3-contrib's
MaskablePPO. It needs the optional ``rl`` extra (``pip install
"openenv-adaptive-project-manager[rl]"`` or ``uv sync --extra rl``)::

    import gymnasium as gym
    import apm_env.gym_env  # registers apm_env/ProjectManager-v0

    env = gym.make("apm_env/ProjectManager-v0", task_id="generated_easy")
    obs, info = env.reset(seed=0)
    masks = env.unwrapped.action_masks()

Scenarios
---------
``task_id`` is one TASK_REGISTRY id or a sequence of them (one is drawn per
episode). For a generated scenario ("generated_easy", ...) each episode draws
a project seed from the ``split`` range of tasks/splits.py (TRAIN_SEEDS by
default; pass ``split="test"`` for held-out evaluation). Both draws use the
env's ``np_random``, so ``reset(seed=s)`` replays the same project, and since
the simulation is deterministic for a given project, the same actions replay
the same episode. ``reset(options={"task_id": ..., "scenario_seed": ...})``
picks the scenario explicitly.

Observation layout
------------------
A flat ``Box(0, 1, (n,), float32)``; every feature is scaled into [0, 1].
Tasks, employees and risks are padded to ``max_tasks``, ``max_employees`` and
``max_risks`` slots (slot i is the i-th entry of the observation's list; a
padded slot is all zeros, ``present`` = 0). Segments, in order (see
``observation_layout()`` for offsets, ``split_observation()`` to cut a vector
back into named arrays):

``global`` (GLOBAL_FEATURES)
    day / total_days, days_remaining / total_days, remaining budget share,
    project_completion, critical_path_progress, average_burnout,
    stakeholder_satisfaction, blocked and overdue task shares, contractor
    hired / on the team, low priority deferred, emergency funding used,
    escalations left (share), whether the next day is a weekend, whether risk
    mitigation and contractor release are enabled, and the shares of task and
    employee slots in use.
``tasks`` (max_tasks x TASK_FEATURES)
    present, status one-hot (TASK_STATUSES), priority one-hot (PRIORITIES),
    critical path, remaining / original effort (/2), original effort
    (/EFFORT_SCALE), dependencies met, share of the team assigned, has a
    deadline, days to the deadline (/total_days), has a fixed cost, fixed cost
    (/budget), share of unresolved tasks waiting on it.
``employees`` (max_employees x EMPLOYEE_FEATURES)
    present, available, burnout, workload, productivity (/1.5), has a task,
    days on the current task (/RAMP_SCALE), days until back (/total_days),
    is the contractor.
``skill_match`` (max_employees x max_tasks)
    tasks/skills.py skill_match of each employee for each task's skill.
``assigned`` (max_employees x max_tasks)
    1 where the employee is currently assigned to the task.
``risks`` (max_risks x RISK_FEATURES)
    present, triggered, mitigated, has a trigger day, days to it
    (/total_days), probability, can be mitigated now.

Values are those the agent sees (with partial observability, the noisy
effort estimates and only the risks that happened).

Action layout
-------------
``MultiDiscrete`` with, in order:

- one entry per employee slot, ``2 + max_tasks`` choices: KEEP (0, leave
  them as they are), REST (1, ProjectAction.rest) or ASSIGN_OFFSET + j
  (assign them to task slot j);
- the contingency action (CONTINGENCIES, "none" first);
- escalation: 0 for none, or 1 + j to escalate task slot j
  (reprioritized_tasks);
- risk mitigation: 0 for none, or 1 + r to mitigate risk slot r;
- contractor release: 0 or 1.

Choices on padded slots are ignored. Cutting scope is not in the action
space.

Action masks
------------
``action_masks()`` returns the flat boolean mask MaskablePPO expects (the
per-entry masks concatenated). It allows only choices the environment
accepts: an available employee, a task that is unresolved with its
dependencies done (and, with ``mask_unskilled``, one the employee has some
skill for), contingencies not used up (no overtime on a weekend), escalation
of a non-critical unresolved task while escalations are left (and
``escalation=True``), mitigation of a visible, unmitigated, linked risk
before its trigger day when the option is on and the budget covers it, and
release only when that option is on and there is a contractor. Choices that
are each valid but conflict within one day are dropped when the action is
decoded (reported in ``info["dropped"]``): an assignment or escalation of a
low-priority task on the day it is deferred, the contractor's assignment on
the day they are released, and a mitigation the contractor's fee leaves no
budget for.

One case can't be masked from the observation: an event at the start of the
next day (an illness) can take an employee off work before the day's
assignments, so the environment rejects that employee's assignment or rest.
The message in ``info["message"]`` says so.

Reward and info
---------------
The step reward is the environment's (scaled) ``reward``. ``info`` carries
``raw_reward``, ``reward_breakdown``, ``message``, ``day``, ``task_id``,
``scenario_seed``, ``dropped`` and, on the final step, ``final_score`` and
``scoring_version``. Episodes end by termination (the deadline, completion or
a failure); the wrapper never truncates.
"""

from __future__ import annotations

import functools
import warnings
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray

from .models import (
    RESOLVED_TASK_STATUSES,
    Assignment,
    EmployeeState,
    ProjectAction,
    ProjectObservation,
    TaskState,
)
from .policies.base import CONTINGENCIES
from .render import render_text
from .server.engine.contingency import CONTRACTOR_ID
from .server.environment import AdaptiveProjectManagerEnv
from .tasks import TASK_REGISTRY, UnknownTaskError, is_seeded
from .tasks.risks import linked_risk_id
from .tasks.skills import skill_match
from .tasks.splits import SPLITS

ENV_ID = "apm_env/ProjectManager-v0"

TASK_STATUSES: Tuple[str, ...] = (
    "todo",
    "in_progress",
    "blocked",
    "done",
    "cancelled",
    "deferred",
    "dropped",
)
PRIORITIES: Tuple[str, ...] = ("low", "medium", "high", "critical")

GLOBAL_FEATURES: Tuple[str, ...] = (
    "day",
    "days_remaining",
    "budget_remaining",
    "project_completion",
    "critical_path_progress",
    "average_burnout",
    "stakeholder_satisfaction",
    "blocked_tasks",
    "overdue_tasks",
    "contractor_hired",
    "contractor_on_team",
    "low_priority_deferred",
    "emergency_funding_used",
    "escalations_left",
    "next_day_weekend",
    "risk_mitigation_enabled",
    "contractor_release_enabled",
    "task_slots_used",
    "employee_slots_used",
)
TASK_FEATURES: Tuple[str, ...] = (
    "present",
    *(f"status_{s}" for s in TASK_STATUSES),
    *(f"priority_{p}" for p in PRIORITIES),
    "critical_path",
    "remaining_ratio",
    "original_effort",
    "dependencies_met",
    "assigned_share",
    "has_deadline",
    "deadline_slack",
    "has_fixed_cost",
    "fixed_cost",
    "downstream_share",
)
EMPLOYEE_FEATURES: Tuple[str, ...] = (
    "present",
    "available",
    "burnout",
    "workload",
    "productivity",
    "has_task",
    "days_on_task",
    "days_away",
    "is_contractor",
)
RISK_FEATURES: Tuple[str, ...] = (
    "present",
    "triggered",
    "mitigated",
    "has_trigger_day",
    "days_to_trigger",
    "probability",
    "mitigable",
)

#: Per-employee choices: leave as is, rest today, or ASSIGN_OFFSET + task slot.
KEEP = 0
REST = 1
ASSIGN_OFFSET = 2

#: Effort (person-days) that scales to 1.0 in the task features.
EFFORT_SCALE = 20.0
#: Days on one task that scale to 1.0 in the employee features.
RAMP_SCALE = 10.0
#: Productivity modifier that scales to 1.0.
PRODUCTIVITY_SCALE = 1.5

FloatArray = NDArray[np.float32]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]


def _clip01(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


class ProjectManagerGymEnv(gym.Env[FloatArray, IntArray]):
    """
    A Gymnasium environment around AdaptiveProjectManagerEnv.

    See the module docstring for the observation and action layouts, the
    masks and the info keys.

    Args:
        task_id: A TASK_REGISTRY id, or several to draw one from per episode.
        max_tasks: Task slots (tasks beyond them are not observed or
            assignable; a warning is emitted once).
        max_employees: Employee slots (likewise).
        max_risks: Risk slots (likewise).
        split: Seed range ("train" or "test") generated projects are drawn from.
        escalation: Whether escalation choices are ever unmasked.
        mask_unskilled: Mask assignments of an employee with no matching or
            related skill for the task (they would add no work).
        render_mode: None, or "ansi" (``render()`` returns the ASCII text of
            apm_env.render.render_text for the current state).
    """

    metadata: Dict[str, Any] = {"render_modes": ["ansi"]}

    def __init__(
        self,
        task_id: Union[str, Sequence[str]] = "easy",
        max_tasks: int = 32,
        max_employees: int = 8,
        max_risks: int = 8,
        split: str = "train",
        escalation: bool = True,
        mask_unskilled: bool = True,
        render_mode: Optional[str] = None,
    ) -> None:
        if render_mode not in (None, "ansi"):
            raise ValueError(f"render_mode {render_mode!r} is not supported (use None or 'ansi')")
        task_ids = [task_id] if isinstance(task_id, str) else list(task_id)
        if not task_ids:
            raise ValueError("task_id must name at least one scenario")
        for tid in task_ids:
            if tid.lower().strip() not in TASK_REGISTRY:
                raise UnknownTaskError(tid)
        if split not in SPLITS:
            raise ValueError(f"Unknown split {split!r} (known: {', '.join(SPLITS)})")
        if min(max_tasks, max_employees, max_risks) < 1:
            raise ValueError("max_tasks, max_employees and max_risks must be at least 1")
        self.task_ids: List[str] = task_ids
        self.max_tasks = max_tasks
        self.max_employees = max_employees
        self.max_risks = max_risks
        self.split = split
        self.escalation = escalation
        self.mask_unskilled = mask_unskilled
        self.render_mode = render_mode

        self.env = AdaptiveProjectManagerEnv()
        self._obs: Optional[ProjectObservation] = None
        self._task_id: str = task_ids[0]
        self._scenario_seed: Optional[int] = None
        self._warned_overflow = False

        self._layout = self._build_layout()
        size = sum(int(np.prod(shape)) for _, shape in self._layout.values())
        self.observation_space = spaces.Box(0.0, 1.0, shape=(size,), dtype=np.float32)
        self.action_space = spaces.MultiDiscrete(self.action_nvec())

    # ------------------------------------------------------------------ layout

    def _build_layout(self) -> Dict[str, Tuple[int, Tuple[int, ...]]]:
        shapes: List[Tuple[str, Tuple[int, ...]]] = [
            ("global", (len(GLOBAL_FEATURES),)),
            ("tasks", (self.max_tasks, len(TASK_FEATURES))),
            ("employees", (self.max_employees, len(EMPLOYEE_FEATURES))),
            ("skill_match", (self.max_employees, self.max_tasks)),
            ("assigned", (self.max_employees, self.max_tasks)),
            ("risks", (self.max_risks, len(RISK_FEATURES))),
        ]
        layout: Dict[str, Tuple[int, Tuple[int, ...]]] = {}
        offset = 0
        for name, shape in shapes:
            layout[name] = (offset, shape)
            offset += int(np.prod(shape))
        return layout

    def observation_layout(self) -> Dict[str, Tuple[int, Tuple[int, ...]]]:
        """Segment name -> (start offset, shape) in the flat observation."""
        return dict(self._layout)

    def split_observation(self, observation: FloatArray) -> Dict[str, FloatArray]:
        """Cut a flat observation into its named segments (see observation_layout)."""
        out: Dict[str, FloatArray] = {}
        for name, (start, shape) in self._layout.items():
            size = int(np.prod(shape))
            out[name] = observation[start : start + size].reshape(shape)
        return out

    def action_nvec(self) -> IntArray:
        """Choices per MultiDiscrete entry (see the module docstring)."""
        return np.array(
            [ASSIGN_OFFSET + self.max_tasks] * self.max_employees
            + [len(CONTINGENCIES), 1 + self.max_tasks, 1 + self.max_risks, 2],
            dtype=np.int64,
        )

    @property
    def _contingency_index(self) -> int:
        return self.max_employees

    # ------------------------------------------------------------------- gym API

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[FloatArray, Dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}
        # Always draw both, so the draws (and hence the episodes) after a
        # seeded reset don't depend on the options given.
        drawn_task = self.task_ids[int(self.np_random.integers(len(self.task_ids)))]
        seeds = SPLITS[self.split]
        drawn_seed = int(self.np_random.integers(seeds.start, seeds.stop))

        task_id = str(options.get("task_id", drawn_task))
        loader = TASK_REGISTRY.get(task_id.lower().strip())
        if loader is None:
            raise UnknownTaskError(task_id)
        scenario_seed: Optional[int] = None
        if is_seeded(loader):
            scenario_seed = int(options.get("scenario_seed", drawn_seed))
            self._obs = self.env.reset(task_id=task_id, seed=scenario_seed)
        else:
            self._obs = self.env.reset(task_id=task_id)
        self._task_id = task_id
        self._scenario_seed = scenario_seed
        info = self._info(self._obs, dropped=[])
        return self._encode(self._obs), info

    def step(
        self, action: Union[IntArray, Sequence[int]]
    ) -> Tuple[FloatArray, float, bool, bool, Dict[str, Any]]:
        if self._obs is None:
            raise RuntimeError("Call reset() before step()")
        project_action, dropped = self.decode_action(action)
        obs = self.env.step(project_action)
        self._obs = obs
        reward = float(obs.reward or 0.0)
        info = self._info(obs, dropped=dropped)
        return self._encode(obs), reward, bool(obs.done), False, info

    def render(self) -> Optional[str]:
        """The current state as ASCII text when ``render_mode="ansi"``, else None."""
        if self.render_mode != "ansi":
            return None
        return render_text(self.observation)

    def _info(self, obs: ProjectObservation, dropped: List[str]) -> Dict[str, Any]:
        info: Dict[str, Any] = {
            "task_id": self._task_id,
            "scenario_seed": self._scenario_seed,
            "day": obs.day,
            "message": obs.message,
            "raw_reward": obs.raw_reward,
            "reward_breakdown": dict(obs.reward_breakdown),
            "dropped": dropped,
        }
        if obs.done:
            info["final_score"] = obs.final_score
            info["scoring_version"] = obs.scoring_version
        return info

    @property
    def observation(self) -> ProjectObservation:
        """The environment's latest ProjectObservation."""
        if self._obs is None:
            raise RuntimeError("Call reset() first")
        return self._obs

    # ---------------------------------------------------------------- helpers

    def _slots(self, obs: ProjectObservation) -> Tuple[List[TaskState], List[EmployeeState]]:
        tasks = obs.tasks[: self.max_tasks]
        employees = obs.employees[: self.max_employees]
        overflow = (
            len(obs.tasks) > self.max_tasks
            or len(obs.employees) > self.max_employees
            or len(obs.risks) > self.max_risks
        )
        if overflow and not self._warned_overflow:
            self._warned_overflow = True
            warnings.warn(
                f"Scenario {self._task_id!r} has more tasks ({len(obs.tasks)}), employees "
                f"({len(obs.employees)}) or risks ({len(obs.risks)}) than the slots "
                f"({self.max_tasks}/{self.max_employees}/{self.max_risks}); the extra ones "
                "are not observed or controllable",
                UserWarning,
                stacklevel=3,
            )
        return tasks, employees

    @staticmethod
    def _deps_met(task: TaskState, statuses: Mapping[str, str]) -> bool:
        # As the environment checks it: unknown dependency ids are ignored.
        return all(statuses.get(dep, "done") == "done" for dep in task.dependencies)

    def _next_day_weekend(self, obs: ProjectObservation) -> bool:
        return self.env.sim_config.weekends and self.env._is_weekend(obs.day + 1)

    def _mitigable(self, obs: ProjectObservation) -> List[bool]:
        """Whether each risk slot can be mitigated today (see EventsMixin._process_mitigations)."""
        risks = obs.risks[: self.max_risks]
        cfg = self.env.sim_config
        if not cfg.risk_mitigation:
            return [False] * len(risks)
        ps = self.env.get_project_state()
        linked = {
            linked_risk_id(event, ps.risks)
            for event in self.env._task_config.get("scheduled_events", [])
        }
        out = []
        for risk in risks:
            out.append(
                not risk.mitigated
                and not risk.triggered
                and risk.trigger_day is not None
                and obs.day + 1 < risk.trigger_day
                and risk.id in linked
                and obs.budget_remaining >= cfg.risk_mitigation_cost
            )
        return out

    # ---------------------------------------------------------------- encoding

    def _encode(self, obs: ProjectObservation) -> FloatArray:
        ps = self.env.get_project_state()
        cfg = self.env.sim_config
        tasks, employees = self._slots(obs)
        total_days = max(1, ps.total_days)
        n_tasks = max(1, len(obs.tasks))
        team = max(1, len(obs.employees))
        statuses = {t.id: t.status for t in obs.tasks}
        task_slot = {t.id: j for j, t in enumerate(tasks)}
        max_escalations = cfg.max_reprioritizations
        escalations_left = (
            (max_escalations - ps.reprioritizations_used) / max_escalations
            if max_escalations > 0
            else 0.0
        )

        g = [
            obs.day / total_days,
            obs.days_remaining / total_days,
            obs.budget_remaining / ps.budget_total if ps.budget_total > 0 else 0.0,
            obs.project_completion,
            obs.critical_path_progress,
            obs.average_burnout,
            ps.stakeholder_satisfaction,
            obs.blocked_tasks / n_tasks,
            obs.overdue_tasks / n_tasks,
            float(ps.contractor_hired),
            float(any(e.id == CONTRACTOR_ID for e in obs.employees)),
            float(ps.low_priority_deferred),
            float(ps.emergency_funding_used),
            escalations_left,
            float(self._next_day_weekend(obs)),
            float(cfg.risk_mitigation),
            float(cfg.contractor_release),
            min(len(obs.tasks), self.max_tasks) / self.max_tasks,
            min(len(obs.employees), self.max_employees) / self.max_employees,
        ]

        task_rows = np.zeros((self.max_tasks, len(TASK_FEATURES)), dtype=np.float32)
        for j, t in enumerate(tasks):
            downstream = sum(
                1
                for o in obs.tasks
                if t.id in o.dependencies and o.status not in RESOLVED_TASK_STATUSES
            )
            slack = (t.deadline_day - obs.day) / total_days if t.deadline_day is not None else 1.0
            row = [
                1.0,
                *(float(t.status == s) for s in TASK_STATUSES),
                *(float(t.priority == p) for p in PRIORITIES),
                float(t.is_critical_path),
                t.remaining_effort / t.original_effort / 2 if t.original_effort > 0 else 0.0,
                t.original_effort / EFFORT_SCALE,
                float(self._deps_met(t, statuses)),
                len(t.assigned_employees) / team,
                float(t.deadline_day is not None),
                slack,
                float(t.fixed_cost > 0),
                t.fixed_cost / ps.budget_total if ps.budget_total > 0 else 0.0,
                downstream / n_tasks,
            ]
            task_rows[j] = [_clip01(v) for v in row]

        emp_rows = np.zeros((self.max_employees, len(EMPLOYEE_FEATURES)), dtype=np.float32)
        match = np.zeros((self.max_employees, self.max_tasks), dtype=np.float32)
        assigned = np.zeros((self.max_employees, self.max_tasks), dtype=np.float32)
        for i, e in enumerate(employees):
            away = (
                (e.unavailable_until - (obs.day + 1)) / total_days
                if not e.available and e.unavailable_until is not None
                else 0.0
            )
            row = [
                1.0,
                float(e.available),
                e.burnout,
                e.workload,
                e.productivity_modifier / PRODUCTIVITY_SCALE,
                float(e.assigned_task_id is not None),
                e.days_on_current_task / RAMP_SCALE,
                away,
                float(e.id == CONTRACTOR_ID),
            ]
            emp_rows[i] = [_clip01(v) for v in row]
            for j, t in enumerate(tasks):
                match[i, j] = _clip01(skill_match(t.required_skill, e.skills, e.skill_levels))
            if e.assigned_task_id is not None and e.assigned_task_id in task_slot:
                assigned[i, task_slot[e.assigned_task_id]] = 1.0

        risk_rows = np.zeros((self.max_risks, len(RISK_FEATURES)), dtype=np.float32)
        mitigable = self._mitigable(obs)
        for r, risk in enumerate(obs.risks[: self.max_risks]):
            to_trigger = (
                (risk.trigger_day - obs.day) / total_days if risk.trigger_day is not None else 0.0
            )
            row = [
                1.0,
                float(risk.triggered),
                float(risk.mitigated),
                float(risk.trigger_day is not None),
                to_trigger,
                risk.probability,
                float(mitigable[r]),
            ]
            risk_rows[r] = [_clip01(v) for v in row]

        parts = [
            np.array([_clip01(v) for v in g], dtype=np.float32),
            task_rows.ravel(),
            emp_rows.ravel(),
            match.ravel(),
            assigned.ravel(),
            risk_rows.ravel(),
        ]
        return np.concatenate(parts).astype(np.float32)

    # ------------------------------------------------------------------- masks

    def action_masks(self) -> BoolArray:
        """
        The flat validity mask of the action space (sb3-contrib convention).

        One block per MultiDiscrete entry, concatenated; True = allowed.
        Choice 0 of every entry (KEEP, "none", no escalation, no mitigation,
        no release) is always allowed.
        """
        obs = self.observation
        ps = self.env.get_project_state()
        cfg = self.env.sim_config
        tasks, employees = self._slots(obs)
        statuses = {t.id: t.status for t in obs.tasks}
        assignable = [
            t.status not in RESOLVED_TASK_STATUSES and self._deps_met(t, statuses) for t in tasks
        ]
        blocks: List[BoolArray] = []

        for i in range(self.max_employees):
            m = np.zeros(ASSIGN_OFFSET + self.max_tasks, dtype=np.bool_)
            m[KEEP] = True
            if i < len(employees) and employees[i].available:
                emp = employees[i]
                m[REST] = True
                for j, t in enumerate(tasks):
                    if not assignable[j]:
                        continue
                    if self.mask_unskilled and (
                        skill_match(t.required_skill, emp.skills, emp.skill_levels) <= 0
                    ):
                        continue
                    m[ASSIGN_OFFSET + j] = True
            blocks.append(m)

        contingency = np.ones(len(CONTINGENCIES), dtype=np.bool_)
        contingency[CONTINGENCIES.index("request_overtime")] = not self._next_day_weekend(obs)
        contingency[CONTINGENCIES.index("hire_contractor")] = not ps.contractor_hired
        contingency[CONTINGENCIES.index("defer_low_priority_work")] = not ps.low_priority_deferred
        contingency[
            CONTINGENCIES.index("request_emergency_funding")
        ] = not ps.emergency_funding_used
        blocks.append(contingency)

        escalate = np.zeros(1 + self.max_tasks, dtype=np.bool_)
        escalate[0] = True
        if self.escalation and ps.reprioritizations_used < cfg.max_reprioritizations:
            for j, t in enumerate(tasks):
                escalate[1 + j] = t.priority != "critical" and t.status not in (
                    RESOLVED_TASK_STATUSES
                )
        blocks.append(escalate)

        mitigate = np.zeros(1 + self.max_risks, dtype=np.bool_)
        mitigate[0] = True
        for r, ok in enumerate(self._mitigable(obs)):
            mitigate[1 + r] = ok
        blocks.append(mitigate)

        release = np.array(
            [
                True,
                cfg.contractor_release
                and (
                    ps.contractor_arrival_day is not None
                    or any(e.id == CONTRACTOR_ID for e in obs.employees)
                ),
            ],
            dtype=np.bool_,
        )
        blocks.append(release)
        return np.concatenate(blocks)

    # ---------------------------------------------------------------- decoding

    def decode_action(
        self, action: Union[IntArray, Sequence[int]]
    ) -> Tuple[ProjectAction, List[str]]:
        """
        The ProjectAction for a MultiDiscrete action, and the sub-actions dropped.

        Choices on padded slots are ignored; choices that conflict within the
        day (see the module docstring) are dropped and listed.
        """
        obs = self.observation
        ps = self.env.get_project_state()
        cfg = self.env.sim_config
        tasks, employees = self._slots(obs)
        values = [int(v) for v in np.asarray(action).ravel()]
        expected = len(self.action_nvec())
        if len(values) != expected:
            raise ValueError(f"Expected an action with {expected} entries, got {len(values)}")
        dropped: List[str] = []

        c = self._contingency_index
        contingency = CONTINGENCIES[values[c]] if 0 <= values[c] < len(CONTINGENCIES) else "none"
        escalate_slot = values[c + 1] - 1
        mitigate_slot = values[c + 2] - 1
        release = values[c + 3] == 1
        # Whether the release goes through (and so takes the contractor off the team)
        releasing = release and cfg.contractor_release and ps.contractor_arrival_day is None

        # Tasks today's deferral will take out before assignments run
        deferred_today: Set[str] = set()
        if contingency == "defer_low_priority_work" and not ps.low_priority_deferred:
            deferred_today = {
                t.id
                for t in obs.tasks
                if t.priority == "low" and t.status in ("todo", "blocked", "in_progress")
            }

        rest: List[str] = []
        assignments: List[Assignment] = []
        for i, choice in enumerate(values[: self.max_employees]):
            if i >= len(employees) or choice == KEEP:
                continue
            emp_id = employees[i].id
            if choice == REST:
                rest.append(emp_id)
                continue
            j = choice - ASSIGN_OFFSET
            if not 0 <= j < len(tasks):
                continue
            task_id = tasks[j].id
            if task_id in deferred_today:
                dropped.append(f"assign {emp_id}->{task_id} (deferred today)")
                continue
            if releasing and emp_id == CONTRACTOR_ID:
                dropped.append(f"assign {emp_id}->{task_id} (contractor released today)")
                continue
            assignments.append(Assignment(employee_id=emp_id, task_id=task_id))

        reprioritized: List[str] = []
        if 0 <= escalate_slot < len(tasks):
            task_id = tasks[escalate_slot].id
            if task_id in deferred_today:
                dropped.append(f"escalate {task_id} (deferred today)")
            else:
                reprioritized.append(task_id)

        mitigate: List[str] = []
        risks = obs.risks[: self.max_risks]
        if 0 <= mitigate_slot < len(risks):
            risk_id = risks[mitigate_slot].id
            budget = obs.budget_remaining
            if contingency == "hire_contractor" and not ps.contractor_hired:
                budget -= self.env._task_config.get("daily_burn_rate", 3000) * 2
            if cfg.risk_mitigation and budget < cfg.risk_mitigation_cost:
                dropped.append(f"mitigate {risk_id} (no budget after hiring)")
            else:
                mitigate.append(risk_id)

        return (
            ProjectAction(
                assignments=assignments,
                rest=rest,
                contingency_action=contingency,
                reprioritized_tasks=reprioritized,
                mitigate_risks=mitigate,
                release_contractor=release,
            ),
            dropped,
        )


def make_vec_env(
    n: int,
    scenario: Union[str, Sequence[str]] = "easy",
    split: str = "train",
    async_: bool = False,
    **env_kwargs: Any,
) -> "gym.vector.VectorEnv":
    """
    ``n`` ProjectManagerGymEnv copies behind a ``gymnasium.vector`` env (plan #115).

    ``scenario`` and ``split`` are the env's ``task_id`` and ``split``; other
    keyword arguments (``max_tasks``, ``escalation``, ...) go to every copy.
    ``async_=True`` runs each copy in its own process
    (``gymnasium.vector.AsyncVectorEnv``), otherwise they run in turn in this
    one (``SyncVectorEnv``).

    ``vec.reset(seed=s)`` seeds copy k with ``s + k``, so copies draw different
    projects and the same ``s`` replays the whole batch. Finished copies reset
    on their next step (Gymnasium's default next-step autoreset).

    Action masks: ``vec_action_masks(vec)`` stacks every copy's
    ``action_masks()`` into an ``(n, sum(nvec))`` boolean array. For
    sb3-contrib's MaskablePPO, whose own vec-env API calls
    ``env_method("action_masks")``, either wrap the same factory in sb3's
    ``DummyVecEnv``/``SubprocVecEnv`` or compute masks from this env and pass
    them as ``model.predict(obs, action_masks=vec_action_masks(vec))``.
    """
    if n < 1:
        raise ValueError("n must be at least 1")

    # A partial (not a closure) so it pickles for worker processes
    factory = functools.partial(ProjectManagerGymEnv, scenario, split=split, **env_kwargs)
    factory()  # validate in the parent so errors aren't hidden in workers
    fns = [factory] * n
    if async_:
        return gym.vector.AsyncVectorEnv(fns)
    return gym.vector.SyncVectorEnv(fns)


def vec_action_masks(vec_env: "gym.vector.VectorEnv") -> BoolArray:
    """Stack the action masks of every copy of a make_vec_env env: ``(n, sum(nvec))``."""
    masks = vec_env.call("action_masks")  # type: ignore[attr-defined]
    return np.stack([np.asarray(m, dtype=np.bool_) for m in masks])


def register_env() -> None:
    """Register ENV_ID with Gymnasium (done on import; safe to call again)."""
    if ENV_ID not in gym.registry:
        gym.register(id=ENV_ID, entry_point="apm_env.gym_env:ProjectManagerGymEnv")


register_env()

__all__ = [
    "ASSIGN_OFFSET",
    "EMPLOYEE_FEATURES",
    "ENV_ID",
    "GLOBAL_FEATURES",
    "KEEP",
    "PRIORITIES",
    "REST",
    "RISK_FEATURES",
    "TASK_FEATURES",
    "TASK_STATUSES",
    "ProjectManagerGymEnv",
    "make_vec_env",
    "register_env",
    "vec_action_masks",
]
