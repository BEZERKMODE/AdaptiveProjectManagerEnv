"""
Procedural scenarios: a whole project generated from a seed (plan #106).

generate_scenario(seed, difficulty) builds a scenario config in the same
format as the YAML files in tasks/scenarios/ (it goes through the same
loader, tasks/loader.py build_scenario, and so the same validation): a task
dependency graph, a team whose skills cover every task, a budget and a
timeline sized from the work, and scheduled disruptions, each forecast by a
risk it is linked to. The same seed and settings always give the same
scenario, and the scenario's own ``seed`` (which drives the simulation's
random streams: effort uncertainty, technical debt, stochastic risks) is the
generation seed, so the same seed also gives the same trajectory for the
same actions.

The generator is registered as task ids ``generated`` (medium difficulty),
``generated_easy``, ``generated_medium`` and ``generated_hard`` (see
tasks/__init__.py). For these, ``reset(seed=N)`` generates scenario N; with
no seed it generates scenario 0.

Difficulty knobs (GeneratorSettings): the number of tasks and employees, the
dependency density, the number of disruptions, and the schedule slack (how
many days beyond the estimated minimum the deadline allows), plus whether
technical debt is on (as in the hand-authored medium and hard scenarios). Each
difficulty is a preset of these; generate_scenario takes any of them as overrides.
"""

import hashlib
import math
import random
from dataclasses import dataclass, fields, replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from .loader import build_scenario

# Generated task ids: "generated" is the medium preset.
GENERATED_TASK_PREFIX = "generated"
DEFAULT_DIFFICULTY = "medium"

# Skills a generated project draws its tasks from, grouped in families of
# related work (tasks/skills.py relates most of them pairwise), with the
# kinds of task each one names. Every skill is in tasks/skills.KNOWN_SKILLS.
SKILL_TASKS: Dict[str, Tuple[str, ...]] = {
    "ui_design": ("Wireframes", "Design System", "UX Review", "Visual Design"),
    "frontend": ("Web Client", "Dashboard UI", "Settings Pages", "Onboarding Flow"),
    "backend": ("Core Services", "Business Logic", "Background Jobs", "Notification Service"),
    "api": ("Public API", "API Gateway", "Partner Integration", "Webhooks"),
    "database": ("Data Model", "Query Tuning", "Reporting Tables", "Schema Design"),
    "migration": ("Data Migration", "Legacy Import", "Backfill"),
    "testing": ("Integration Tests", "Regression Suite", "Load Tests"),
    "qa": ("Acceptance Testing", "Release QA", "Exploratory Testing"),
    "devops": ("CI Pipeline", "Deployment Automation", "Monitoring"),
    "infrastructure": ("Cloud Setup", "Network Hardening", "Environment Provisioning"),
    "security": ("Threat Model", "Security Review", "Access Controls"),
    "compliance": ("Compliance Audit", "Privacy Review"),
    "documentation": ("User Guide", "API Reference", "Runbooks"),
}

# Skill families: a project's skills are a few whole families, so its team
# can cover related work at partial credit as in the shipped scenarios.
SKILL_FAMILIES: Tuple[Tuple[str, ...], ...] = (
    ("frontend", "ui_design"),
    ("backend", "api", "database"),
    ("testing", "qa"),
    ("devops", "infrastructure"),
    ("security", "compliance"),
    ("migration",),
    ("documentation",),
)

PROJECT_NAMES: Tuple[str, ...] = (
    "Billing Portal",
    "Customer Dashboard",
    "Inventory Service",
    "Partner API",
    "Analytics Platform",
    "Booking System",
    "Support Console",
    "Search Revamp",
    "Payments Gateway",
    "Field Ops App",
)
PROJECT_KINDS: Tuple[str, ...] = ("Launch", "Rebuild", "Migration", "Upgrade", "Rollout")

EMPLOYEE_NAMES: Tuple[str, ...] = (
    "Avery",
    "Blake",
    "Casey",
    "Drew",
    "Emery",
    "Finley",
    "Harper",
    "Jordan",
    "Kai",
    "Logan",
    "Morgan",
    "Parker",
    "Quinn",
    "Riley",
    "Sage",
    "Taylor",
)

PRIORITIES: Tuple[str, ...] = ("low", "medium", "high", "critical")
EVENT_KINDS: Tuple[str, ...] = (
    "employee_unavailable",
    "task_effort_increase",
    "add_task",
    "burnout_check",
)

# Daily cost of one employee; a scenario's burn rate is this times the team size.
DAILY_COST_PER_EMPLOYEE = 1000.0


@dataclass(frozen=True)
class GeneratorSettings:
    """The difficulty knobs of a generated scenario."""

    #: Tasks known at reset (disruptions may add more).
    num_tasks: int
    #: Employees at the start.
    num_employees: int
    #: Chance that a task depends on each earlier task (at most 3 dependencies).
    dependency_density: float
    #: Scheduled disruptions (illness, scope growth, urgent work, burnout checks).
    disruptions: int
    #: Deadline margin over the estimated minimum schedule, as a fraction (0.3 = 30%).
    slack: float
    #: Budget margin over the team's cost for the whole timeline, as a fraction.
    budget_margin: float = 0.2
    #: Turn on technical debt (SimConfig.technical_debt): poorly matched solo work spawns bugs.
    technical_debt: bool = False
    #: Share of the team who are juniors, working at junior_level in all their skills.
    junior_share: float = 0.0
    #: Proficiency of a junior in each of their skills (EmployeeState.skill_levels).
    junior_level: float = 0.6
    #: SimConfig.communication_overhead: team-wide cost of coordination (0: off).
    communication_overhead: float = 0.0
    #: SimConfig.contractor_lead_time: days from hiring a contractor to their first day.
    contractor_lead_time: int = 0

    def check(self) -> None:
        """Raise ValueError if a knob is out of range."""
        problems = []
        if not 2 <= self.num_tasks <= 40:
            problems.append(f"num_tasks must be 2..40, not {self.num_tasks}")
        if not 1 <= self.num_employees <= len(EMPLOYEE_NAMES):
            problems.append(
                f"num_employees must be 1..{len(EMPLOYEE_NAMES)}, not {self.num_employees}"
            )
        if not 0 <= self.dependency_density <= 1:
            problems.append(f"dependency_density must be 0..1, not {self.dependency_density}")
        if not 0 <= self.disruptions <= 10:
            problems.append(f"disruptions must be 0..10, not {self.disruptions}")
        if not 0 <= self.slack <= 3:
            problems.append(f"slack must be 0..3, not {self.slack}")
        if not 0 <= self.budget_margin <= 3:
            problems.append(f"budget_margin must be 0..3, not {self.budget_margin}")
        if not isinstance(self.technical_debt, bool):
            problems.append(f"technical_debt must be true or false, not {self.technical_debt!r}")
        if not 0 <= self.junior_share <= 1:
            problems.append(f"junior_share must be 0..1, not {self.junior_share}")
        if not 0 < self.junior_level <= 1:
            problems.append(f"junior_level must be above 0 and at most 1, not {self.junior_level}")
        if not 0 <= self.communication_overhead <= 0.2:
            problems.append(
                f"communication_overhead must be 0..0.2, not {self.communication_overhead}"
            )
        if not 0 <= self.contractor_lead_time <= 5:
            problems.append(f"contractor_lead_time must be 0..5, not {self.contractor_lead_time}")
        if problems:
            raise ValueError("Invalid generator settings: " + "; ".join(problems))


#: The settings of each difficulty. Sizes are ranges, drawn per seed.
DIFFICULTIES: Dict[str, Dict[str, Any]] = {
    "easy": {
        "num_tasks": (5, 7),
        "num_employees": (3, 3),
        "dependency_density": 0.25,
        "disruptions": 0,
        "slack": 0.5,
        "budget_margin": 0.3,
        "technical_debt": False,
    },
    "medium": {
        "num_tasks": (8, 10),
        "num_employees": (4, 4),
        "dependency_density": 0.3,
        "disruptions": 2,
        "slack": 0.3,
        "budget_margin": 0.2,
        "technical_debt": True,
    },
    "hard": {
        "num_tasks": (12, 15),
        "num_employees": (5, 5),
        "dependency_density": 0.35,
        "disruptions": 5,
        "slack": 0.05,
        "budget_margin": 0.1,
        "technical_debt": True,
    },
    # Harder than hard on every axis (plan #112): a bigger, more tangled
    # project, more disruptions, no schedule slack, half hard's budget
    # margin, half the team juniors, team-wide communication overhead and a
    # contractor who takes two days to arrive. The deadline estimate accounts for the juniors and
    # the communication cost, so the schedule is tight, not impossible.
    "expert": {
        "num_tasks": (16, 20),
        "num_employees": (5, 6),
        "dependency_density": 0.5,
        "disruptions": 8,
        "slack": 0.0,
        "budget_margin": 0.05,
        "technical_debt": True,
        "junior_share": 0.5,
        "junior_level": 0.6,
        "communication_overhead": 0.02,
        "contractor_lead_time": 2,
    },
}


def generated_task_id(difficulty: str) -> str:
    """The canonical task id of a difficulty's generated scenarios."""
    return f"{GENERATED_TASK_PREFIX}_{difficulty}"


def _rng(seed: int, difficulty: str) -> random.Random:
    """A generator stream for (seed, difficulty), stable across Python versions."""
    digest = hashlib.sha256(f"apm-generator:{difficulty}:{seed}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def settings_for(difficulty: str, seed: int = 0, **overrides: Any) -> GeneratorSettings:
    """The settings ``generate_scenario`` uses: the difficulty's preset, sizes drawn for ``seed``."""
    if difficulty not in DIFFICULTIES:
        raise ValueError(f"Unknown difficulty {difficulty!r} (known: {', '.join(DIFFICULTIES)})")
    known = {f.name for f in fields(GeneratorSettings)}
    unknown = sorted(set(overrides) - known)
    if unknown:
        raise ValueError(f"Unknown generator setting(s): {', '.join(unknown)}")
    rng = _rng(seed, difficulty + ":size")
    preset = DIFFICULTIES[difficulty]
    values: Dict[str, Any] = {
        key: rng.randint(*value) if isinstance(value, tuple) else value
        for key, value in preset.items()
    }
    settings = replace(GeneratorSettings(**values), **overrides)
    settings.check()
    return settings


def _project_skills(rng: random.Random, settings: GeneratorSettings) -> List[str]:
    """The skills the project's tasks need: a few skill families."""
    families = list(SKILL_FAMILIES)
    rng.shuffle(families)
    # Always some building work: start from the frontend or backend family
    core = [f for f in families if "frontend" in f or "backend" in f]
    others = [f for f in families if f not in core]
    wanted = max(3, min(len(SKILL_TASKS), settings.num_tasks // 2 + 1))
    skills: List[str] = []
    for family in core + others:
        if len(skills) >= wanted:
            break
        skills.extend(family)
    return skills


def _tasks(
    rng: random.Random, settings: GeneratorSettings, skills: Sequence[str]
) -> List[Dict[str, Any]]:
    """The task graph: each task may depend on earlier ones, so it is acyclic."""
    used_names: Set[str] = set()
    tasks: List[Dict[str, Any]] = []
    for i in range(settings.num_tasks):
        # Every project skill gets a task before any is repeated
        skill = skills[i] if i < len(skills) else rng.choice(list(skills))
        name = _task_name(rng, skill, used_names)
        earlier = [t["id"] for t in tasks]
        deps = [t for t in earlier if rng.random() < settings.dependency_density]
        if len(deps) > 3:
            deps = sorted(rng.sample(deps, 3), key=earlier.index)
        effort = float(rng.choice((1.0, 1.5, 2.0, 2.0, 2.5, 3.0, 3.0, 4.0)))
        tasks.append(
            {
                "id": f"task_{i + 1}",
                "name": name,
                "priority": rng.choices(PRIORITIES, weights=(2, 4, 4, 2))[0],
                "required_skill": skill,
                "original_effort": effort,
                "remaining_effort": effort,
                "dependencies": deps,
                "is_critical_path": False,
            }
        )
    for task in _longest_path(tasks):
        task["is_critical_path"] = True
        if task["priority"] in ("low", "medium"):
            task["priority"] = "high"
    return tasks


def _task_name(rng: random.Random, skill: str, used: Set[str]) -> str:
    options = [n for n in SKILL_TASKS[skill] if n not in used]
    name = rng.choice(options) if options else f"{rng.choice(SKILL_TASKS[skill])} {len(used) + 1}"
    used.add(name)
    return name


def _longest_path(tasks: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The chain of tasks with the most total effort (the critical path)."""
    by_id = {t["id"]: t for t in tasks}
    best: Dict[str, Tuple[float, Optional[str]]] = {}
    for task in tasks:  # Dependencies always come earlier
        prev = max(task["dependencies"], key=lambda d: best[d][0], default=None)
        length = task["original_effort"] + (best[prev][0] if prev is not None else 0.0)
        best[task["id"]] = (length, prev)
    end: Optional[str] = max(best, key=lambda t: best[t][0])
    path = []
    while end is not None:
        path.append(by_id[end])
        end = best[end][1]
    return path[::-1]


def _team(
    rng: random.Random, settings: GeneratorSettings, skills: Sequence[str]
) -> List[Dict[str, Any]]:
    """Employees whose skills between them cover every project skill."""
    names = rng.sample(EMPLOYEE_NAMES, settings.num_employees)
    owned: List[List[str]] = [[] for _ in names]
    order = list(skills)
    rng.shuffle(order)
    # Spread the required skills round-robin, so all of them are covered
    for i, skill in enumerate(order):
        owned[i % len(owned)].append(skill)
    # Then give everyone a second (and sometimes third) skill
    for mine in owned:
        target = max(len(mine), rng.choice((2, 2, 3)))
        spare = [s for s in skills if s not in mine]
        rng.shuffle(spare)
        mine.extend(spare[: target - len(mine)])
    return [
        {"id": f"emp_{i + 1}", "name": name, "skills": mine}
        for i, (name, mine) in enumerate(zip(names, owned))
    ]


def _contractor_skills(
    rng: random.Random, team: Sequence[Dict[str, Any]], skills: Sequence[str]
) -> List[str]:
    """Three skills for the contractor, preferring the team's single points of failure."""
    holders = {s: sum(1 for e in team if s in e["skills"]) for s in skills}
    ranked = sorted(skills, key=lambda s: (holders[s], rng.random()))
    return ranked[:3]


def _make_juniors(
    rng: random.Random, settings: GeneratorSettings, team: Sequence[Dict[str, Any]]
) -> None:
    """Turn round(junior_share x team size) employees into juniors (skill_levels)."""
    count = round(settings.junior_share * len(team))
    for emp in rng.sample(list(team), count):
        emp["skill_levels"] = {skill: settings.junior_level for skill in emp["skills"]}


def _level(emp: Dict[str, Any], skill: str) -> float:
    return float(emp.get("skill_levels", {}).get(skill, 1.0))


def _schedule_days(
    tasks: Sequence[Dict[str, Any]],
    settings: GeneratorSettings,
    team: Sequence[Dict[str, Any]],
) -> int:
    """
    The deadline: the estimated minimum schedule plus the slack.

    The estimate is the larger of the critical path's effort and the total
    effort spread over the team, each inflated for the simulation's friction
    (ramp-up days, effort uncertainty, partial skill matches, rest). Juniors
    and communication overhead (the expert preset) slow the team down, so the
    estimate divides each critical task's effort by the best level anyone has
    in its skill, and the team's capacity is the sum of everyone's mean
    level times the communication factor of the whole team working; without
    them both are exactly the plain sums.
    """
    best = {
        t["required_skill"]: max(
            (_level(e, t["required_skill"]) for e in team if t["required_skill"] in e["skills"]),
            default=1.0,
        )
        for t in tasks
    }
    critical: float = sum(
        t["original_effort"] / best[t["required_skill"]] for t in tasks if t["is_critical_path"]
    )
    total: float = sum(t["original_effort"] for t in tasks)
    capacity: float = sum(sum(_level(e, s) for s in e["skills"]) / len(e["skills"]) for e in team)
    if settings.communication_overhead > 0:
        n = len(team)
        capacity /= 1 + settings.communication_overhead * n * (n - 1) / 2
    estimate = max(critical * 1.3, total * 1.3 / (capacity * 0.7))
    return max(5, math.ceil(estimate * (1 + settings.slack)) + settings.disruptions)


def _disruptions(
    rng: random.Random,
    settings: GeneratorSettings,
    tasks: List[Dict[str, Any]],
    team: Sequence[Dict[str, Any]],
    total_days: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Scheduled events and the risks that forecast them, linked by risk_id."""
    events: List[Dict[str, Any]] = []
    risks: List[Dict[str, Any]] = []
    skills = sorted({s for e in team for s in e["skills"]})
    latest = max(2, int(total_days * 0.75))
    kinds = list(EVENT_KINDS)
    for n in range(settings.disruptions):
        kind = kinds[n % len(kinds)] if n < len(kinds) else rng.choice(kinds)
        day = rng.randint(2, latest)
        risk_id = f"risk_{n + 1}"
        if kind == "employee_unavailable":
            emp = rng.choice(list(team))
            duration = rng.randint(1, 3)
            event = {
                "employee_id": emp["id"],
                "duration": duration,
                "message": f"{emp['name']} is unavailable for {duration} day(s)",
            }
            risk = ("Key person unavailable", f"{emp['name']} out for {duration} day(s)")
        elif kind == "task_effort_increase":
            task = rng.choice(tasks)
            extra = float(rng.choice((1.0, 1.5, 2.0, 3.0)))
            event = {
                "task_id": task["id"],
                "effort_increase": extra,
                "message": f"{task['name']} is bigger than estimated (+{extra:g} effort)",
            }
            risk = ("Scope growth", f"{task['name']} +{extra:g} effort")
        elif kind == "add_task":
            skill = rng.choice(skills)
            effort = float(rng.choice((1.0, 1.5, 2.0)))
            new_id = f"task_{len(tasks) + sum(1 for e in events if e['type'] == 'add_task') + 1}"
            event = {
                "task": {
                    "id": new_id,
                    "name": f"Urgent: {rng.choice(SKILL_TASKS[skill])} Fix",
                    "priority": "critical",
                    "required_skill": skill,
                    "original_effort": effort,
                    "remaining_effort": effort,
                    "dependencies": [],
                    "is_critical_path": True,
                    "deadline_day": min(total_days, day + 3),
                },
                "message": f"Urgent work added: must be done by day {min(total_days, day + 3)}",
            }
            risk = ("Urgent request", "An urgent critical task is added")
        else:  # burnout_check
            affected = rng.sample(skills, min(2, len(skills)))
            event = {
                "threshold": rng.choice((0.5, 0.6, 0.7)),
                "affected_skills": affected,
                "productivity_penalty": 0.5,
                "duration": rng.randint(2, 4),
                "message": "A tired team is slowing down " + " and ".join(affected) + " work",
            }
            risk = ("Burnout impact", "If burnout is high, some work slows down")
        events.append({"day": day, "type": kind, **event, "risk_id": risk_id})
        risks.append(
            {
                "id": risk_id,
                "name": risk[0],
                "probability": 1.0,
                "impact": risk[1],
                "trigger_day": day,
            }
        )
    order = sorted(range(len(events)), key=lambda i: events[i]["day"])
    return [events[i] for i in order], [risks[i] for i in order]


def generate_scenario_data(
    seed: int = 0, difficulty: str = DEFAULT_DIFFICULTY, **overrides: Any
) -> Dict[str, Any]:
    """
    The plain data of generated scenario ``seed`` (as a YAML file would hold it).

    ``overrides`` replace the difficulty's GeneratorSettings fields
    (num_tasks, num_employees, dependency_density, disruptions, slack,
    budget_margin, technical_debt, junior_share, junior_level,
    communication_overhead, contractor_lead_time).
    """
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError(f"A generated scenario's seed must be an integer, not {seed!r}")
    settings = settings_for(difficulty, seed, **overrides)
    rng = _rng(seed, difficulty)
    skills = _project_skills(rng, settings)
    tasks = _tasks(rng, settings, skills)
    team = _team(rng, settings, skills)
    if settings.junior_share > 0:
        # Own stream, so the other presets' scenarios are unchanged
        _make_juniors(_rng(seed, difficulty + ":juniors"), settings, team)
    total_days = _schedule_days(tasks, settings, team)
    events, risks = _disruptions(rng, settings, tasks, team, total_days)
    daily_burn_rate = DAILY_COST_PER_EMPLOYEE * settings.num_employees
    budget = math.ceil(daily_burn_rate * total_days * (1 + settings.budget_margin) / 1000) * 1000
    data: Dict[str, Any] = {
        "task_id": generated_task_id(difficulty),
        "name": f"{rng.choice(PROJECT_NAMES)} {rng.choice(PROJECT_KINDS)} "
        f"(generated, {difficulty}, seed {seed})",
        "seed": seed,
        "total_days": total_days,
        "budget_total": float(budget),
        "daily_burn_rate": daily_burn_rate,
        "contractor_skills": _contractor_skills(rng, team, skills),
        "employees": team,
        "tasks": tasks,
        "risks": risks,
        "scheduled_events": events,
    }
    sim_config: Dict[str, Any] = {}
    if settings.technical_debt:
        sim_config["technical_debt"] = True
    if settings.communication_overhead > 0:
        sim_config["communication_overhead"] = settings.communication_overhead
    if settings.contractor_lead_time > 0:
        sim_config["contractor_lead_time"] = settings.contractor_lead_time
    if sim_config:
        data["sim_config"] = sim_config
    return data


def generate_scenario(
    seed: int = 0, difficulty: str = DEFAULT_DIFFICULTY, **overrides: Any
) -> Dict[str, Any]:
    """
    Generated scenario ``seed`` at ``difficulty``, as a validated scenario config.

    Built from generate_scenario_data by the YAML loader's build_scenario, so
    it has the same shape as a shipped scenario and passes validate_scenario.

    Raises:
        ValueError: for an unknown difficulty, invalid settings or a bad seed.
    """
    data = generate_scenario_data(seed, difficulty, **overrides)
    return build_scenario(data, source=f"<generated {difficulty} seed {seed}>")


class GeneratedTask:
    """
    TASK_REGISTRY entry for a difficulty's generated scenarios.

    Unlike a fixed scenario's loader it takes the seed: the environment
    calls it with reset()'s seed (0 when none is given).
    """

    #: The environment passes reset()'s seed to seeded registry entries.
    seeded = True

    def __init__(self, difficulty: str) -> None:
        if difficulty not in DIFFICULTIES:
            raise ValueError(f"Unknown difficulty {difficulty!r}")
        self.difficulty = difficulty

    def __call__(self, seed: Optional[int] = None) -> Dict[str, Any]:
        return generate_scenario(0 if seed is None else seed, self.difficulty)

    def __repr__(self) -> str:
        return f"GeneratedTask({self.difficulty!r})"


def is_seeded(loader: Callable[..., Dict[str, Any]]) -> bool:
    """Whether a TASK_REGISTRY entry generates its scenario from reset()'s seed."""
    return bool(getattr(loader, "seeded", False))
