"""
Base grader logic for the Adaptive Project Manager Environment.

Final score formula:
    score = (
        0.35 * completion_score
        + 0.25 * deadline_score
        + 0.15 * budget_score
        + 0.15 * team_health_score
        + 0.10 * stakeholder_satisfaction
    )

Quality (a scenario-level rule): in a scenario that turns on the optional
quality_tracking mechanic, the environment sets state.quality_score at
release (the share of the delivered effort that shipped without an escaped
bug), and the score becomes

    (1 - QUALITY_WEIGHT) * score + QUALITY_WEIGHT * quality_score

before the scenario grader's own adjustments. Without it (quality_score is
None, as in every shipped scenario) the formula above is unchanged.
"""

from typing import TYPE_CHECKING, Dict, Optional

if TYPE_CHECKING:
    from ..models import ProjectState

# Share of the final score given to the quality score when the scenario has
# quality tracking on; the other components keep their relative weights.
QUALITY_WEIGHT = 0.10


def compute_final_score(state: "ProjectState") -> float:
    """
    Compute the final score for a completed project.

    Args:
        state: The final ProjectState

    Returns:
        Score in [0.0, 1.0]
    """
    # 1. Completion score (35%)
    # Based on fraction of tasks completed, weighted by priority
    completion_score = _compute_completion_score(state)

    # 2. Deadline score (25%)
    # Based on whether project finished on time
    deadline_score = _compute_deadline_score(state)

    # 3. Budget score (15%)
    # Based on remaining budget
    budget_score = _compute_budget_score(state)

    # 4. Team health score (15%)
    # Based on average burnout levels
    team_health_score = _compute_team_health_score(state)

    # 5. Stakeholder satisfaction (10%)
    # Based on meeting critical path milestones
    stakeholder_score = state.stakeholder_satisfaction

    # Combine scores
    final_score = (
        0.35 * completion_score
        + 0.25 * deadline_score
        + 0.15 * budget_score
        + 0.15 * team_health_score
        + 0.10 * stakeholder_score
    )

    # Quality, only for scenarios with quality tracking (see the module docstring)
    if state.quality_score is not None:
        final_score = (1 - QUALITY_WEIGHT) * final_score + QUALITY_WEIGHT * state.quality_score

    # Clamp to [0, 1]
    return max(0.0, min(1.0, final_score))


def _compute_completion_score(state: "ProjectState") -> float:
    """
    Compute task completion score weighted by priority.

    Uses each task's original (scenario-defined) priority, so escalating a
    task to critical doesn't change its weight.
    """
    if not state.tasks:
        return 0.0

    # Keyed by Optional[str]: original_priority is typed Optional (filled in by
    # TaskState's validator), and .get(None) just falls back to 1.0.
    priority_weights: Dict[Optional[str], float] = {
        "critical": 4.0,
        "high": 3.0,
        "medium": 2.0,
        "low": 1.0,
    }

    total_weight = 0.0
    completed_weight = 0.0

    # Cancelled tasks (the buy-vs-build alternative not taken) are out of scope.
    for task in state.tasks:
        if not task.in_scope:
            continue
        weight = priority_weights.get(task.original_priority, 1.0)
        total_weight += weight
        if task.status == "done":
            completed_weight += weight

    if total_weight == 0:
        return 0.0

    return completed_weight / total_weight


def _compute_deadline_score(state: "ProjectState") -> float:
    """
    Compute the deadline score: was the critical path delivered, and how early?

    - 0.0 if any in-scope critical-path task is unfinished at the end. The
      critical path is the scenario's (original_is_critical_path): tasks the
      agent escalated don't join it.
    - Otherwise 0.8, plus an early-finish bonus of unused_days / total_days
      (capped at 0.2), where unused_days = total_days - day.

    There is no "late" case: the environment ends every episode by
    total_days, so a project that misses its deadline ends with critical-path
    work unfinished and scores 0. A state past total_days (which the
    environment never produces) is scored as finishing on the deadline.

    A project with tasks negotiated out of its scope ("dropped", only with
    the scope_negotiation option) earns no early-finish bonus: finishing
    early by delivering less isn't finishing early, so a cut can't buy the
    bonus (it scores 0.8 when the critical path is done). Projects without
    dropped tasks, which includes every shipped scenario, are unaffected.
    """
    # All in-scope critical tasks must be done for any deadline score
    critical_tasks = [t for t in state.tasks if t.original_is_critical_path and t.in_scope]
    if not all(t.status == "done" for t in critical_tasks):
        return 0.0

    if state.total_days <= 0 or any(t.status == "dropped" for t in state.tasks):
        return 0.8
    # A failed project's settled days (see ProjectState.settled_days) are used,
    # so failing early earns no early-finish bonus.
    unused_days = max(0, state.total_days - state.day - state.settled_days)
    return 0.8 + min(unused_days / state.total_days, 0.2)


def _compute_budget_score(state: "ProjectState") -> float:
    """
    Compute budget score based on spending against the original budget.

    The budget is the scenario's own (budget_original), not budget_total:
    emergency funding lets a project keep going but doesn't make the same
    spending look cheaper, so it never raises this score. Spending beyond
    the original budget is penalized even if funding covered it.
    """
    budget = state.budget_original if state.budget_original is not None else state.budget_total
    if budget <= 0:
        return 0.0

    budget_remaining = budget - state.budget_spent
    budget_ratio = budget_remaining / budget

    if budget_remaining >= 0:
        # Under budget - full score with bonus for savings
        return 0.7 + min(budget_ratio * 0.3, 0.3)
    else:
        # Over budget - penalty
        over_ratio = abs(budget_remaining) / budget
        return max(0.0, 0.7 - over_ratio)


def _compute_team_health_score(state: "ProjectState") -> float:
    """Compute team health score based on burnout levels."""
    if not state.employees:
        return 1.0

    avg_burnout = sum(e.burnout for e in state.employees) / len(state.employees)

    # Lower burnout = higher score
    # 0 burnout = 1.0 score
    # 1.0 burnout = 0.0 score
    return max(0.0, 1.0 - avg_burnout)
