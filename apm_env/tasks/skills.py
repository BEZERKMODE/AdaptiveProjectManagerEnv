"""
Skills and how well an employee's skills match a task.

An employee with a task's required skill works on it at full speed (an exact
match). One who only has a *related* skill gets partial credit: they know the
area well enough to make progress, at half speed and with enough quality to
avoid technical debt. Any other employee contributes nothing.

Related skills are listed explicitly in RELATED_SKILL_PAIRS (the relation is
symmetric). A skill that isn't listed, e.g. one a custom scenario introduces,
only matches exactly.

Proficiency (optional): an employee may have a level from 0 to 1 for each of
their skills (EmployeeState.skill_levels). A skill without a level counts as
fully proficient (1.0), so employees without levels, as in every shipped
scenario, match exactly as described above. With levels, a skill's credit is
scaled by its level (see skill_match).
"""

from typing import Dict, FrozenSet, Iterable, Mapping, Optional, Set, Tuple

# Match scores: the share of a full working day an employee contributes
# before productivity modifiers (burnout, ramp-up, overtime, ...).
EXACT_MATCH = 1.0
RELATED_MATCH = 0.5
NO_MATCH = 0.0

# Pairs of skills close enough that either one gives partial credit for a task
# needing the other.
RELATED_SKILL_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("frontend", "ui_design"),  # Building the UI vs designing it
    ("backend", "api"),  # APIs are backend services
    ("backend", "database"),  # Backend developers work with the data layer
    ("database", "migration"),  # Migrations are mostly data and schema work
    ("testing", "qa"),  # Writing tests vs running QA
    ("devops", "infrastructure"),  # Operating vs provisioning infrastructure
    ("security", "compliance"),  # Audits cover security controls
)

# Skills of the contractor the agent can hire when a scenario doesn't set
# "contractor_skills" (AdaptiveProjectManagerEnv.CONTRACTOR_SKILLS).
DEFAULT_CONTRACTOR_SKILLS: Tuple[str, ...] = ("frontend", "backend", "testing")

# Every skill the shipped scenarios and their contractors use; each one has an
# entry in RELATED_SKILLS (tests/test_skills.py checks this).
KNOWN_SKILLS: FrozenSet[str] = frozenset(
    {
        "api",
        "backend",
        "compliance",
        "database",
        "devops",
        "documentation",
        "frontend",
        "infrastructure",
        "migration",
        "qa",
        "security",
        "testing",
        "ui_design",
    }
)


def _build_related(pairs: Iterable[Tuple[str, str]]) -> Dict[str, FrozenSet[str]]:
    related: Dict[str, Set[str]] = {skill: set() for skill in KNOWN_SKILLS}
    for a, b in pairs:
        related.setdefault(a, set()).add(b)
        related.setdefault(b, set()).add(a)
    return {skill: frozenset(others) for skill, others in related.items()}


# Skill -> the skills that give partial credit for it.
RELATED_SKILLS: Dict[str, FrozenSet[str]] = _build_related(RELATED_SKILL_PAIRS)


def related_skills(skill: str) -> FrozenSet[str]:
    """The skills that give partial credit for ``skill`` (empty if none)."""
    return RELATED_SKILLS.get(skill, frozenset())


def skill_match(
    required_skill: str,
    skills: Iterable[str],
    levels: Optional[Mapping[str, float]] = None,
) -> float:
    """
    How well an employee with ``skills`` matches a task needing ``required_skill``.

    Each of the employee's skills gives credit for the task: EXACT_MATCH for
    the required skill itself, RELATED_MATCH for a related one, nothing
    otherwise, multiplied by the employee's proficiency in that skill
    (``levels``, 0-1; a skill without a level counts as 1.0). The match is the
    best credit any of their skills gives. Without levels this is EXACT_MATCH
    if they have the skill, RELATED_MATCH if they have a related one, and
    NO_MATCH otherwise.
    """
    skills = set(skills)
    levels = levels or {}
    best = NO_MATCH
    if required_skill in skills:
        best = EXACT_MATCH * levels.get(required_skill, 1.0)
    for skill in skills & related_skills(required_skill):
        best = max(best, RELATED_MATCH * levels.get(skill, 1.0))
    return best
