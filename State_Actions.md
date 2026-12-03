# State and Action Space Design for `AdaptiveProjectManagerEnv`

This document defines what the agent can **observe** and what it can **do** at each step.
The state/action design is compact, interpretable, and expressive enough to model realistic project-management decisions.

## At a Glance

- Observation space captures project health, team state, task state, and active risks.
- Action space supports assignment, reprioritization, and strategic contingency actions.
- Task progress is continuous via remaining effort, which enables long-running work.
- Design prioritizes reproducibility, readability, and OpenEnv compatibility.

## Design Principles

The state and action spaces are designed to be:

- small enough for efficient model context usage,
- rich enough for meaningful decision-making,
- interpretable by humans,
- easy to serialize and validate through OpenEnv.

The intent is not to model every real-world detail. The intent is to include the minimum information needed for strong sequential decisions.

---

## Observation Space

At each step, the agent receives a structured observation that answers:

> What is the current state of the project?

The observation has four components:

1. Global project state
2. Employee state
3. Task state
4. Active risk state

### Global Project State

```python
class Observation(BaseModel):
    day: int
    days_remaining: int
    budget_remaining: float
    project_completion: float
    blocked_tasks: int
    overdue_tasks: int
    average_burnout: float
```

| Field | Meaning |
| --- | --- |
| `day` | Last working day completed (0 right after `reset()`; the first step works day 1). With the optional `weekends` calendar some days are weekend days, not worked but counted |
| `days_remaining` | Working days left before the deadline (`total_days - day`) |
| `budget_remaining` | Remaining available budget |
| `project_completion` | Fraction of total effort completed |
| `blocked_tasks` | Number of tasks that cannot start yet |
| `overdue_tasks` | Unresolved tasks whose `deadline_day` has passed (critical-path tasks without one use the project deadline, `total_days`) |
| `average_burnout` | Mean burnout across employees |

These fields give the agent a compact view of urgency, schedule pressure, and overall project health.

### Employee State

```python
class EmployeeState(BaseModel):
    id: str
    skills: list[str]
    skill_levels: dict[str, float]  # optional; {} = every skill at 1.0
    available: bool
    assigned_task_id: Optional[str]
    workload: float
    burnout: float
```

| Field | Meaning |
| --- | --- |
| `id` | Unique employee identifier |
| `skills` | Skills the employee can contribute |
| `skill_levels` | Optional proficiency from 0 to 1 per skill (default `{}`: every skill at 1.0) |
| `available` | Whether the employee can currently work |
| `assigned_task_id` | Current task assignment (if any) |
| `workload` | Current workload in $[0,1]$ |
| `burnout` | Current burnout in $[0,1]$ |

`workload` and `burnout` are critical because they create delayed effects.

Example:

- Reusing the same employee repeatedly can improve short-term throughput,
- but increases burnout risk and can reduce long-run score.

### Task State

```python
class TaskState(BaseModel):
    id: str
    priority: Literal["low", "medium", "high", "critical"]
    status: Literal["todo", "in_progress", "blocked", "done", "cancelled", "deferred", "dropped"]
    required_skill: str
    remaining_effort: float
    dependencies: list[str]
    is_critical_path: bool
```

| Field | Meaning |
| --- | --- |
| `id` | Unique task identifier |
| `priority` | Business importance |
| `status` | Current task status: `blocked` = waiting on unfinished dependencies; `cancelled` = the buy-vs-build alternative not taken (out of scope); `deferred` = dropped by `defer_low_priority_work` (counts as undelivered); `dropped` = cut with `cut_scope` (optional `scope_negotiation`; counts as undelivered) |
| `required_skill` | Skill needed for efficient completion |
| `remaining_effort` | Work remaining (in day-equivalent effort units) |
| `fixed_cost` | Fixed financial cost to begin execution (e.g., license purchase) |
| `mutually_exclusive_with` | Alternative branch task ID to auto-cancel if this completes |
| `dependencies` | Upstream tasks that must complete first |
| `is_critical_path` | Whether delay directly affects deadline |
| `quality` | Quality (0-1) of the work that delivered the task; set when it is done, only with the optional `quality_tracking` mechanic (otherwise `None`) |

`remaining_effort` makes long-running tasks explicit, which is essential for planning depth.

With the optional `partial_observability` mechanic (`sim_config: {partial_observability: true}`), `original_effort` and `remaining_effort` in observations are estimates: the true values × a fixed factor per task in [1 − `observation_noise`, 1 + `observation_noise`] (default 0.25), seeded and constant for the episode. The simulation and the grader use the true values (`get_project_state()` holds them).

### Risk State

```python
class RiskState(BaseModel):
    id: str
    name: str
    probability: float  # 0-1; used by the stochastic_risks option
    impact: str
    triggered: bool
    trigger_day: Optional[int]
    mitigated: bool  # set by the risk_mitigation option
```

Typical risk types:

- employee absence,
- vendor delay,
- urgent requirement,
- burnout escalation.

Risk state allows proactive decisions instead of purely reactive ones: the agent sees every risk, its `impact` and its `trigger_day` from day 0 (except with the optional `partial_observability` mechanic, which lists a risk only once it has happened, without its `impact` text).

A risk is a forecast of the scenario's scheduled events linked to it. The events do the damage; the risk reports it. An event is linked to a risk by an explicit `risk_id`, or else to the one risk whose `trigger_day` is the event's day (`apm_env/tasks/risks.py`; an event with neither belongs to no risk and always happens).

**Default (every shipped scenario).** Every risk fires deterministically: `triggered` becomes `true` on `trigger_day`, when that day's scheduled event fires, and `probability` is not read (a risk with `probability: 0.0` still triggers; the shipped scenarios set it to `1.0`). `tests/test_risks.py` pins this.

**`stochastic_risks` (optional, off by default).** A scenario that sets `sim_config: {stochastic_risks: true}` makes risks random: on its `trigger_day` each risk happens with its `probability`, drawn from a dedicated random stream seeded from the scenario's seed, in scenario order. A risk that happens is `triggered`; one that doesn't stays untriggered (so `day >= trigger_day` and not `triggered` means it passed without happening, also reported in the message), and its linked events are skipped. The draws never depend on the agent's actions. `tests/test_stochastic_risks.py` covers it.

**`risk_mitigation` (optional, off by default).** The agent can mitigate a risk with the `mitigate_risks` action (see [Risk Mitigation](#risk-mitigation)); `mitigated` then becomes `true` and the risk's linked events happen with reduced impact, or not at all. With the option off nothing sets or reads `mitigated`. `tests/test_risk_mitigation.py` covers it.

### Stakeholders (optional)

```python
class StakeholderState(BaseModel):
    id: str
    name: str
    influence: float  # > 0, default 1
    tasks: dict[str, float]  # task id -> weight (> 0)
    satisfaction: float  # 0-1
```

A scenario may define several stakeholders (top-level `stakeholders` key). The observation's `stakeholders` lists them with their current satisfaction; it is empty for scenarios without them (every shipped one), which have a single implicit stakeholder tracking the critical path. Each stakeholder judges the project by the delivered share of the work they weight (weight × estimated effort) against the calendar, and the project's `stakeholder_satisfaction` is their influence-weighted mean (README, "Optional Mechanics").

---

## Modeling Long-Running Tasks

Tasks are not completed in one step. Each task tracks effort over time.

Let $E_t$ be remaining effort at day $t$:

$$
E_t = \text{remaining effort at day } t
$$

Daily update rule:

$$
E_{t+1} = \max(0, E_t - P_t)
$$

where $P_t$ is total productivity applied to that task on day $t$.

### Productivity Formula

For a single assigned employee:

$$
P_t = s
$$

where:

- $s = 1.0$ for a strong skill match,
- $s = 0.5$ for a partial match (a related skill, listed in `apm_env/tasks/skills.py`),
- $s = 0$ otherwise.

With proficiency levels (`skill_levels`, optional scenario data), each of the employee's skills gives its credit (1.0 for the required skill, 0.5 for a related one) times its level, and $s$ is the best of these. A skill without a level counts as 1.0, so without levels $s$ is exactly as above. With the optional `skill_practice` mechanic (`sim_config: {skill_practice: true}`), each day of work on a task raises the worker's level in its required skill by `skill_practice_rate` (default 0.02) up to `skill_practice_cap` (default 1.0), from the next day on; only skills that have a level change.

For $n$ assigned employees:

$$
P_t = \left(\sum_{i=1}^{n} s_i\right) \cdot c(n)
$$

with coordination factor:

$$
c(n) = \frac{1}{1 + 0.15(n-1)}
$$

This models diminishing returns from coordination overhead (The Mythical Man-Month).

With the optional `communication_overhead` mechanic (`sim_config: {communication_overhead: r}`, default 0, off), every task's $P_t$ is also multiplied by a team-wide factor

$$
m(N) = \frac{1}{1 + r \cdot N(N-1)/2}
$$

where $N$ is the number of people working that day (available and assigned to a task in progress) and $N(N-1)/2$ the number of communication channels between them (Brooks's law), so the cost of a large team grows faster than the per-task coordination factor. However, utilizing multiple developers gives **Pair-Programming Immunity**, automatically negating all Technical Debt bugs for that task.

| Employees Assigned | Effective Productivity | Tech Debt Bugs |
| --- | --- | --- |
| 1 | 1.00 | Possible |
| 2 | 1.60 | Zero |
| 3 | 1.80 | Zero |

This creates a key planning decision:

> Concentrate people on one blocker, or distribute them across multiple tasks?

---

## Action Space

At each step, the agent chooses an action that answers:

> What should the project manager do today?

```python
class Action(BaseModel):
    assignments: list[Assignment]
    reprioritized_tasks: list[str]
    contingency_action: Literal[
        "none",
        "request_overtime",
        "hire_contractor",
        "defer_low_priority_work",
        "request_emergency_funding",
    ]
    rest: list[str]  # employees to give today off; default []
    release_contractor: bool  # optional contractor_release mechanic; default False
    cut_scope: list[str]  # optional scope_negotiation mechanic; default []
    mitigate_risks: list[str]  # optional risk_mitigation mechanic; default []
```

### Assignment Actions

```python
class Assignment(BaseModel):
    employee_id: str
    task_id: str
```

The agent may:

- assign one employee to one task,
- assign multiple employees to one task,
- leave some employees idle.

Important constraints and side effects:

- idle employees are penalized when useful work exists,
- unnecessary switching is penalized,
- sustained overload increases burnout.

### Rest Actions

Assignments persist until a task is done, so leaving an employee "unassigned" is not a way to take them off a task. `rest` lists employees to give today off:

- they do no work today, and assignments for them today are rejected (`employee resting today`),
- they keep their current task and its ramp-up progress, and are back tomorrow,
- they are still paid (a day off is not an absence),
- they recover `rest_recovery_rate` burnout (default 0.15, one day of work) instead of the idle rate (0.05).

A day off earns no reward; its cost is the lost day of work. Unknown and already unavailable employees are rejected. Rest is always available: the default empty list changes nothing.

### Reprioritization Actions

The agent can elevate one or more tasks to critical in `reprioritized_tasks`, up to 3 tasks per episode (see the README's "Escalating Tasks").

This is most useful when:

- a disruption occurs,
- a critical task is blocked,
- deadline pressure increases suddenly.

Reprioritization changes scheduling preference in baseline heuristics and downstream execution logic.

### Contingency Actions

Contingency actions model strategic interventions with delayed consequences.

| Action | Primary Effect |
| --- | --- |
| `none` | Continue normal execution |
| `request_overtime` | Increase short-term productivity; increase burnout risk |
| `hire_contractor` | Add temporary capacity; reduce budget |
| `defer_low_priority_work` | Reduce optional scope pressure; may lower stakeholder satisfaction |
| `request_emergency_funding` | Grants +$20,000 instantly (once per episode) but slashes stakeholder satisfaction heavily |

These are high-impact choices and often dominate long-term return.

Two optional mechanics change hiring (both off by default, see the README's "Optional Mechanics"): with `contractor_lead_time: N` a hired contractor joins N days after `hire_contractor` (fee at once, daily cost from arrival), and with `contractor_release: true` the action's `release_contractor: true` lets the contractor go (off the task and the team; no more daily cost; the fee isn't refunded and no contractor can be hired again). Without the option, a release request is refused at no cost.

### Scope Negotiation

`cut_scope` lists tasks to negotiate out of the project today. It only works in scenarios that set `sim_config: {scope_negotiation: true}`; otherwise every request is refused at no cost.

A task can be cut if it is unfinished, not on the critical path (escalated tasks count as on it) and no unfinished task depends on it, so a cut never skips a blocker or strands other work. Cuts are processed before the day's assignments, so the freed employees can be assigned elsewhere the same day.

| | Effect |
| --- | --- |
| Status | `dropped`: resolved (no further work; can't be assigned, escalated or restarted) |
| Scoring | stays in scope and counts as undelivered, like a deferred task: no completion credit, even for work already done; a project with dropped tasks earns no early-finish bonus |
| Cost | stakeholder satisfaction − `scope_cut_satisfaction_cost` (default 0.1) × priority share (critical 1, high 0.75, medium 0.5, low 0.25; original priority) × the share of the task not yet worked |
| Drop vs. split | a task with no work done is dropped; cutting a started task is a split: the work done is delivered (reported in the message) and only the undelivered rest costs satisfaction |

Why no partial credit for a split: unfinished work scores nothing, and crediting the delivered share would let an agent turn every unfinished task into score on the last day for a small satisfaction cost. With the rules above a cut never scores better than doing the task, or than leaving it undone; what it buys is focus (people freed for the critical path). It earns no reward; rejections (unknown, resolved, on the critical path, has dependents) are reported in the message.

### Risk Mitigation

`mitigate_risks` lists risk ids to mitigate today. It only works in scenarios that set `sim_config: {risk_mitigation: true}`; otherwise every request is refused at no cost, so existing clients that never send it are unaffected.

A risk can be mitigated once, before its `trigger_day` (that day's events fire before the agent acts), if at least one scheduled event is linked to it and the remaining budget covers `risk_mitigation_cost` (default $5,000, charged at once). Its linked events then keep `risk_mitigation_impact` (default 0.5) of their impact:

| Event type | Mitigated effect |
| --- | --- |
| `employee_unavailable` | `duration × impact` days, rounded down; 0 days means no absence |
| `task_effort_increase` | `effort_increase × impact` |
| `add_task` | the new task's effort (original and remaining) `× impact` |
| `burnout_check` | the slowdown `1 − productivity_penalty` is multiplied by `impact` |

An impact of 0 prevents the events. A mitigated event is reported with a default message describing the reduced impact. Mitigation earns no reward and doesn't change whether a stochastic risk happens; rejections (unknown risk, already mitigated, too late, nothing linked, not enough budget) are reported in the message.

---

## Why This State/Action Design Works

This design is effective because it is:

- compact enough for fast evaluation,
- expressive enough for long-horizon planning,
- grounded in realistic delivery tradeoffs,
- deterministic and reproducible for fair benchmarking,
- easy to validate via structured schemas.

Most importantly, it creates the core RL property:

> the best action depends on future consequences, not only immediate reward.
