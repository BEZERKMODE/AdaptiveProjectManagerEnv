"""
Beam search over the real environment (plan #113).

The fixed scenarios are deterministic (each has its own seed), so a sequence
of actions always gives the same episode. The planner searches for a
high-scoring sequence day by day:

* State: a copy of the environment (copy.deepcopy), so every step runs the
  real simulation and the real grader; nothing is modelled separately.
* Actions, a reduced space: each day a node is expanded with a handful of
  candidate actions, each a complete plan for the day: which available
  employee works on which workable task (built by a list scheduler that
  orders tasks by their remaining critical chain, with randomised
  priorities, pairing and resting for variety), plus one contingency from a
  sensible subset (none, overtime, hiring the contractor, and emergency
  funding when the budget runs low; deferring work and escalation are left
  out, since they never deliver more). The heuristic policy's own action is
  always a candidate too, as is doing nothing new.
* Value: every child is played to the end by three rollout policies (the
  heuristic, the list scheduler, and the scheduler with bigger teams and
  overtime); its value is the best outcome: the final score (objective
  "score"), or the least undelivered effort, then the score (objective
  "completion"), with ties going to the episode that delivered its work
  earlier. Each rollout is a complete episode, so the best one seen so far
  is a valid answer at any time (the first is the heuristic's own episode,
  so the result is never worse than the heuristic).
* Beam: the best beam_width distinct children (by value) are kept for the
  next day, until every node's episode has ended. With objective "both"
  (the default) one search runs with each objective.

The best score found is a lower bound on the optimum, not the optimum: the
search is far from exhaustive (it only tries a few actions a day out of an
enormous space). Separately from the best score, the planner keeps the best
sequence that delivers every in-scope task before the deadline, which
proves the scenario completable.
"""

import copy
import logging
import random
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from ..models import Assignment, EmployeeState, ProjectAction, ProjectObservation, TaskState
from ..policies.base import Contingency
from ..policies.heuristic import heuristic_action
from ..server.environment import AdaptiveProjectManagerEnv
from ..tasks.skills import EXACT_MATCH, skill_match

PRIORITY_WEIGHT: Dict[str, float] = {"critical": 3.0, "high": 2.0, "medium": 1.0, "low": 0.0}

# Contingencies the planner tries: the ones that can deliver more work.
# defer_low_priority_work and escalation never raise the score of a plan
# that delivers everything, so they are left out of the reduced space.
PLANNER_CONTINGENCIES: Tuple[Contingency, ...] = ("none", "request_overtime", "hire_contractor")

# Emergency funding is only tried when the budget left is below this many
# days of the scenario's daily burn rate.
FUNDING_DAYS = 3

OBJECTIVES = ("both", "score", "completion")


@dataclass(frozen=True)
class BeamSettings:
    """How hard the planner searches."""

    #: Nodes kept from each day to the next.
    beam_width: int = 4
    #: Randomised list-scheduler plans per node and day, on top of the fixed candidates.
    random_candidates: int = 8
    #: Seed of the randomised candidates (the search is deterministic for a seed).
    seed: int = 0
    #: Stop expanding after this many seconds (the best result so far is returned).
    time_limit: Optional[float] = None
    #: What ranks the beam: "score" (the final score), "completion" (the least
    #: undelivered effort at the end, then the score), which looks for a
    #: sequence that delivers everything, or "both": one search with each,
    #: sharing the best results.
    objective: str = "both"

    def __post_init__(self) -> None:
        if self.objective not in OBJECTIVES:
            raise ValueError(f"objective must be one of {OBJECTIVES}, not {self.objective!r}")
        if self.beam_width < 1 or self.random_candidates < 0:
            raise ValueError("beam_width must be at least 1 and random_candidates at least 0")


@dataclass
class SolveResult:
    """What the planner found for one scenario."""

    task_id: str
    #: Best-scoring action sequence found, and its final score.
    actions: List[ProjectAction]
    score: float
    #: Whether that sequence delivers every in-scope task before the deadline.
    completed: bool
    days: int
    #: Best-scoring sequence that delivers every in-scope task (None if none found).
    completing_actions: Optional[List[ProjectAction]]
    completing_score: Optional[float]
    #: The heuristic policy's score on the same scenario, for comparison.
    heuristic_score: float
    #: Least undelivered effort at the end of any episode the search played.
    least_undelivered: float
    settings: BeamSettings
    rollouts: int
    runtime: float
    timed_out: bool = False

    @property
    def completable(self) -> bool:
        """Whether a sequence delivering every in-scope task before the deadline was found."""
        return self.completing_actions is not None

    def summary(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "best_score": self.score,
            "completed": self.completed,
            "days": self.days,
            "completable": self.completable,
            "completing_score": self.completing_score,
            "heuristic_score": self.heuristic_score,
            "least_undelivered_effort": self.least_undelivered,
            "settings": asdict(self.settings),
            "rollouts": self.rollouts,
            "runtime_seconds": self.runtime,
            "timed_out": self.timed_out,
        }


# ---------------------------------------------------------------------------
# Candidate actions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlanStyle:
    """Knobs of one list-scheduler plan."""

    #: Random noise on each task's priority (0: deterministic).
    noise: float = 0.0
    #: Keep employees on the in-progress task they are on.
    keep_current: bool = True
    #: Most people on one task.
    team: int = 2
    #: Least skill credit (tasks/skills.py) of an extra person on a task.
    helper_credit: float = 0.5
    #: Least remaining effort of a task that takes extra people.
    pair_effort: float = 1.5
    #: Burnout at which an employee is given the day off (None: never).
    rest_at: Optional[float] = 0.7
    #: Don't rest anyone on one of the top tasks unless their burnout is above 0.8.
    push: bool = True
    #: Of two mutually exclusive alternatives neither started, take the cheaper one.
    cheap_alternative: bool = True
    #: Weight of the task's priority relative to its remaining critical chain.
    priority_weight: float = 1.0
    contingency: Contingency = "none"


def _alternatives_to_skip(tasks: Sequence[TaskState], cheap: bool) -> Set[str]:
    """Of each mutually exclusive pair, the one not to work on."""
    by_id = {t.id: t for t in tasks}
    skip: Set[str] = set()
    for t in tasks:
        partner = by_id.get(t.mutually_exclusive_with or "")
        if partner is None or t.is_resolved or partner.is_resolved:
            continue
        if t.status == "in_progress" and partner.status != "in_progress":
            skip.add(partner.id)
            continue
        if partner.status == "in_progress":
            continue
        # Neither started: cost in days of work, with money at 10,000 a day
        mine = t.remaining_effort + t.fixed_cost / 10000.0
        theirs = partner.remaining_effort + partner.fixed_cost / 10000.0
        if (mine, t.id) > (theirs, partner.id):
            skip.add(t.id if cheap else partner.id)
    return skip


def _workable(tasks: Sequence[TaskState], skip: Set[str]) -> List[TaskState]:
    by_id = {t.id: t for t in tasks}
    out = []
    for t in tasks:
        if t.status not in ("todo", "in_progress") or t.id in skip:
            continue
        if any((d := by_id.get(dep)) is not None and d.status != "done" for dep in t.dependencies):
            continue
        out.append(t)
    return out


def _chains(tasks: Sequence[TaskState], skip: Set[str]) -> Dict[str, float]:
    """Each unresolved task's remaining effort plus the longest chain of work it unblocks."""
    open_tasks = {t.id: t for t in tasks if not t.is_resolved and t.id not in skip}
    dependents: Dict[str, List[str]] = {tid: [] for tid in open_tasks}
    for t in open_tasks.values():
        for dep in t.dependencies:
            if dep in dependents:
                dependents[dep].append(t.id)
    memo: Dict[str, float] = {}

    def chain(tid: str, depth: int = 0) -> float:
        if tid in memo:
            return memo[tid]
        if depth > len(open_tasks):  # a cycle can't happen (validated), but stay safe
            return 0.0
        tail = max((chain(d, depth + 1) for d in dependents[tid]), default=0.0)
        memo[tid] = open_tasks[tid].remaining_effort + tail
        return memo[tid]

    return {tid: chain(tid) for tid in open_tasks}


def _credit(task: TaskState, emp: EmployeeState) -> float:
    return skill_match(task.required_skill, emp.skills, emp.skill_levels)


def plan_action(
    obs: ProjectObservation, style: PlanStyle, rng: Optional[random.Random] = None
) -> ProjectAction:
    """
    A day's plan from the list scheduler.

    Tasks are taken in order of their remaining critical chain (plus a
    priority and a deadline term, with optional noise); each gets the free
    employee who would do it fastest (exact skill first, juniors slower),
    then leftover exact-skill employees join the top tasks, up to
    ``style.team`` people a task. Of two mutually exclusive alternatives only
    one is worked on. Tired employees get the day off. Employees left without
    new work stay on their current task (the action leaves them alone).
    """
    tasks = list(obs.tasks)
    by_id = {t.id: t for t in tasks}
    skip = _alternatives_to_skip(tasks, style.cheap_alternative)
    workable = _workable(tasks, skip)
    chains = _chains(tasks, skip)
    day = obs.day + 1  # the day this action plays

    def urgency(t: TaskState) -> float:
        if t.deadline_day is None:
            return 0.0
        slack = t.deadline_day - day - t.remaining_effort
        return 4.0 if slack <= 1 else 2.0 / max(slack, 1.0)

    def key(t: TaskState) -> float:
        value = chains.get(t.id, t.remaining_effort)
        value += style.priority_weight * PRIORITY_WEIGHT.get(t.priority, 0.0)
        value += urgency(t)
        if rng is not None and style.noise > 0:
            value *= 1.0 + rng.uniform(-style.noise, style.noise)
        return value

    order = sorted(workable, key=key, reverse=True)
    top = {t.id for t in order[:2]}
    working_staff = [e for e in obs.employees if e.available]

    rest: List[str] = []
    if style.rest_at is not None:
        for emp in working_staff:
            if emp.burnout < style.rest_at:
                continue
            on_top = emp.assigned_task_id in top
            if style.push and on_top and emp.burnout <= 0.8:
                continue
            rest.append(emp.id)
        # Never rest everyone
        if len(rest) == len(working_staff):
            rest = []
    free: List[EmployeeState] = [e for e in working_staff if e.id not in rest]

    staffed: Dict[str, List[str]] = {t.id: [] for t in workable}
    placed: Set[str] = set()
    if style.keep_current:
        for emp in free:
            current = by_id.get(emp.assigned_task_id or "")
            if current is not None and current.id in staffed and _credit(current, emp) > 0:
                staffed[current.id].append(emp.id)
                placed.add(emp.id)

    assignments: List[Assignment] = []

    def place(emp: EmployeeState, task: TaskState) -> None:
        staffed[task.id].append(emp.id)
        placed.add(emp.id)
        if emp.assigned_task_id != task.id:
            assignments.append(Assignment(employee_id=emp.id, task_id=task.id))

    def speed(e: EmployeeState, task: TaskState) -> Tuple[float, float]:
        ramp = 1.0 if e.assigned_task_id == task.id else 0.75
        return (_credit(task, e) * ramp * (0.5 if e.burnout > 0.8 else 1.0), -e.burnout)

    for task in order:
        if staffed[task.id]:
            continue
        candidates = [e for e in free if e.id not in placed and _credit(task, e) > 0]
        if candidates:
            place(max(candidates, key=lambda e: speed(e, task)), task)

    for task in order:
        while len(staffed[task.id]) < style.team and task.remaining_effort >= style.pair_effort:
            helpers = [
                e for e in free if e.id not in placed and _credit(task, e) >= style.helper_credit
            ]
            if not helpers:
                break
            place(max(helpers, key=lambda e: speed(e, task)), task)

    return ProjectAction(assignments=assignments, contingency_action=style.contingency, rest=rest)


def _heuristic(obs: ProjectObservation) -> ProjectAction:
    return heuristic_action(
        tasks=obs.tasks,
        employees=obs.employees,
        day=obs.day,
        days_remaining=obs.days_remaining,
        average_burnout=obs.average_burnout,
    )


def _signature(action: ProjectAction) -> Tuple[Any, ...]:
    return (
        tuple(sorted((a.employee_id, a.task_id) for a in action.assignments)),
        action.contingency_action,
        tuple(sorted(action.rest)),
    )


def candidate_actions(
    obs: ProjectObservation,
    env: AdaptiveProjectManagerEnv,
    rng: random.Random,
    random_candidates: int,
) -> List[ProjectAction]:
    """The reduced action space at a node: distinct candidate plans for the day."""
    ps = env._project
    contingencies: List[Contingency] = ["none", "request_overtime"]
    if not ps.contractor_hired:
        contingencies.append("hire_contractor")
    if (
        not ps.emergency_funding_used
        and obs.budget_remaining < FUNDING_DAYS * env._daily_running_cost(overtime=False)
    ):
        contingencies.append("request_emergency_funding")

    actions: List[ProjectAction] = []
    heuristic = _heuristic(obs)
    actions.append(heuristic)
    for c in contingencies:
        actions.append(heuristic.model_copy(update={"contingency_action": c}))
        for team in (1, 2, 3):
            actions.append(plan_action(obs, PlanStyle(team=team, contingency=c)))
            actions.append(plan_action(obs, PlanStyle(team=team, pair_effort=0.0, contingency=c)))
    actions.append(ProjectAction())  # carry on as things are
    actions.append(plan_action(obs, PlanStyle(keep_current=False)))
    actions.append(plan_action(obs, PlanStyle(rest_at=None)))
    actions.append(plan_action(obs, PlanStyle(cheap_alternative=False)))
    for _ in range(random_candidates):
        style = PlanStyle(
            noise=rng.choice((0.2, 0.4, 0.8)),
            keep_current=rng.random() < 0.75,
            team=rng.choice((1, 2, 2, 3)),
            helper_credit=rng.choice((0.5, EXACT_MATCH)),
            pair_effort=rng.choice((0.0, 1.5, 3.0)),
            rest_at=rng.choice((None, 0.6, 0.7, 0.8)),
            push=rng.random() < 0.7,
            cheap_alternative=rng.random() < 0.85,
            priority_weight=rng.choice((0.0, 1.0, 2.0)),
            contingency=rng.choice(contingencies),
        )
        actions.append(plan_action(obs, style, rng))

    seen: Set[Tuple[Any, ...]] = set()
    unique = []
    for action in actions:
        sig = _signature(action)
        if sig not in seen:
            seen.add(sig)
            unique.append(action)
    return unique


# ---------------------------------------------------------------------------
# Rollouts and the search
# ---------------------------------------------------------------------------


def all_delivered(obs: ProjectObservation) -> bool:
    """Every in-scope task done (cancelled alternatives don't count; deferred ones do)."""
    return all(t.status == "done" for t in obs.tasks if t.in_scope)


def undelivered_effort(obs: ProjectObservation) -> float:
    """Remaining effort of the in-scope tasks not done."""
    return sum(t.remaining_effort for t in obs.tasks if t.in_scope and t.status != "done")


def delivered_effort(obs: ProjectObservation) -> float:
    """Original effort of the in-scope tasks done."""
    return sum(t.original_effort for t in obs.tasks if t.in_scope and t.status == "done")


Value = Tuple[float, float, float]


def _value(obs: ProjectObservation, objective: str, area: float) -> Value:
    """
    How good a finished episode is, best first when sorted in reverse.

    ``area`` is the delivered effort summed over the episode's days (the area
    under its delivery curve): of two episodes that end alike, the one that
    delivered earlier ranks first, which keeps the beam moving when many
    plans lead to the same final outcome.
    """
    score = obs.final_score or 0.0
    if objective == "completion":
        return (-round(undelivered_effort(obs), 6), area, score)
    return (score, area, 0.0)


def _scheduler(obs: ProjectObservation) -> ProjectAction:
    return plan_action(obs, PlanStyle())


def _pushing_scheduler(obs: ProjectObservation) -> ProjectAction:
    """Bigger teams, and overtime while the team is fresh."""
    contingency: Contingency = "request_overtime" if obs.average_burnout < 0.4 else "none"
    return plan_action(
        obs, PlanStyle(team=3, rest_at=0.8, pair_effort=0.0, contingency=contingency)
    )


ROLLOUT_POLICIES: Tuple[Callable[[ProjectObservation], ProjectAction], ...] = (
    _heuristic,
    _scheduler,
    _pushing_scheduler,
)


@dataclass
class _Node:
    env: AdaptiveProjectManagerEnv
    obs: ProjectObservation
    actions: List[ProjectAction] = field(default_factory=list)
    #: Delivered effort summed over the days played so far (see _value).
    area: float = 0.0
    value: Value = (0.0, 0.0, 0.0)


@dataclass
class _Best:
    score: float = -1.0
    actions: List[ProjectAction] = field(default_factory=list)
    completed: bool = False
    days: int = 0
    completing_score: Optional[float] = None
    completing_actions: Optional[List[ProjectAction]] = None
    least_undelivered: float = float("inf")
    rollouts: int = 0

    def offer(self, actions: List[ProjectAction], obs: ProjectObservation) -> None:
        score = obs.final_score if obs.final_score is not None else 0.0
        done_all = all_delivered(obs)
        self.least_undelivered = min(self.least_undelivered, undelivered_effort(obs))
        if score > self.score:
            self.score, self.actions = score, list(actions)
            self.completed, self.days = done_all, obs.day
        if done_all and (self.completing_score is None or score > self.completing_score):
            self.completing_score, self.completing_actions = score, list(actions)


def _rollout(
    node: _Node,
    policy: Callable[[ProjectObservation], ProjectAction],
    best: _Best,
    objective: str = "score",
) -> Value:
    env = copy.deepcopy(node.env)
    obs = node.obs
    actions = list(node.actions)
    area = node.area
    while not obs.done:
        action = policy(obs)
        actions.append(action)
        obs = env.step(action)
        area += delivered_effort(obs)
    best.rollouts += 1
    best.offer(actions, obs)
    return _value(obs, objective, area)


def _state_key(env: AdaptiveProjectManagerEnv) -> Tuple[Any, ...]:
    ps = env._project
    return (
        tuple((t.id, t.status, round(t.remaining_effort, 3)) for t in ps.tasks),
        tuple((e.id, e.assigned_task_id, round(e.burnout, 3), e.available) for e in ps.employees),
        round(ps.budget_spent, 0),
        ps.contractor_hired,
        ps.emergency_funding_used,
    )


def new_env(task_id: str) -> Tuple[AdaptiveProjectManagerEnv, ProjectObservation]:
    env = AdaptiveProjectManagerEnv()
    obs = env.reset(task_id=task_id)
    return env, obs


def solve(task_id: str, settings: BeamSettings = BeamSettings()) -> SolveResult:
    """Beam search for a high-scoring action sequence on a fixed scenario."""
    started = time.perf_counter()
    quiet = logging.getLogger("apm_env")
    level = quiet.level
    quiet.setLevel(logging.WARNING)  # one INFO line per reset/step otherwise
    try:
        return _solve(task_id, settings, started)
    finally:
        quiet.setLevel(level)


def _solve(task_id: str, settings: BeamSettings, started: float) -> SolveResult:
    best = _Best()
    env, obs = new_env(task_id)
    heuristic_score = _rollout(_Node(env, obs), _heuristic, best)[0]
    objectives = ("score", "completion") if settings.objective == "both" else (settings.objective,)
    timed_out = False
    for objective in objectives:
        timed_out = _search(task_id, settings, objective, best, started) or timed_out

    return SolveResult(
        task_id=task_id,
        actions=best.actions,
        score=best.score,
        completed=best.completed,
        days=best.days,
        completing_actions=best.completing_actions,
        completing_score=best.completing_score,
        heuristic_score=heuristic_score,
        least_undelivered=best.least_undelivered,
        settings=settings,
        rollouts=best.rollouts,
        runtime=time.perf_counter() - started,
        timed_out=timed_out,
    )


def _search(
    task_id: str, settings: BeamSettings, objective: str, best: _Best, started: float
) -> bool:
    """One beam search ranked by ``objective``; True if it ran out of time."""
    rng = random.Random(settings.seed)
    env, obs = new_env(task_id)
    beam = [_Node(env, obs)]
    while beam:
        if settings.time_limit is not None and time.perf_counter() - started > settings.time_limit:
            return True
        children: List[_Node] = []
        seen: Set[Tuple[Any, ...]] = set()
        for node in beam:
            for action in candidate_actions(node.obs, node.env, rng, settings.random_candidates):
                child_env = copy.deepcopy(node.env)
                child_obs = child_env.step(action)
                key = _state_key(child_env)
                if key in seen:
                    continue
                seen.add(key)
                child = _Node(
                    child_env,
                    child_obs,
                    [*node.actions, action],
                    area=node.area + delivered_effort(child_obs),
                )
                if child_obs.done:
                    best.rollouts += 1
                    best.offer(child.actions, child_obs)
                    continue
                child.value = max(
                    _rollout(child, policy, best, objective) for policy in ROLLOUT_POLICIES
                )
                children.append(child)
        children.sort(key=lambda n: n.value, reverse=True)
        beam = children[: settings.beam_width]
    return False


def replay(task_id: str, actions: Sequence[ProjectAction]) -> ProjectObservation:
    """Play ``actions`` on a fresh environment; the final observation (the episode must end)."""
    env, obs = new_env(task_id)
    for action in actions:
        if obs.done:
            raise ValueError("The episode ended before the actions ran out")
        obs = env.step(action)
    if not obs.done:
        raise ValueError("The actions ran out before the episode ended")
    return obs
