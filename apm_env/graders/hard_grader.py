"""
Hard Task Grader: Enterprise Migration Crisis

Deterministic grader for the hard task.
Accounts for: compliance audit, vendor delay, production hotfix, key person risk.

End-of-episode burnout is charged twice on purpose (reviewed in plan #45):

1. The base score's team-health component, 0.15 * (1 - avg_burnout), is
   linear: every point of burnout costs the same, whether the team ends at
   0.3 or 0.95.
2. On top of it, this grader subtracts (avg_burnout - 0.6) * 0.25 when the
   average is above 0.6.

The second term is kept because it makes the team-health cost convex, which
the linear term can't express. Above 0.6 the team is on its way to the
simulator's failure modes (productivity halves above 0.8, collapse at 0.9),
and burnout control is one of the things the hard scenario exists to test
(its burnout_check event and key-person risk punish an exhausted team
mid-episode). The 0.6 threshold matches the step reward's burnout penalty
(PENALTY_BURNOUT_THRESHOLD in server/environment.py), so the step signal and
the terminal score agree on where "too much" starts. The marginal cost of
burnout is 0.15 per unit up to 0.6 and 0.40 per unit above it; the extra
term is at most 0.10, so it can't outweigh delivery.
"""

from typing import TYPE_CHECKING

from .base_grader import compute_final_score

if TYPE_CHECKING:
    from ..models import ProjectState

# End-of-episode burnout above this average costs extra (see module docstring)
BURNOUT_PENALTY_THRESHOLD = 0.6
# Extra score lost per unit of average burnout above the threshold
BURNOUT_PENALTY_RATE = 0.25


def grade_hard(state: "ProjectState") -> float:
    """
    Grade the hard task.

    The hard task has 6 disruptions across 22 days and requires effective
    crisis management, long-horizon planning, and burnout control.

    Args:
        state: Final project state

    Returns:
        Score in [0.0, 1.0]
    """
    base_score = compute_final_score(state)

    # Bonus: completed the dynamically-added compliance audit (day 9)
    compliance_task = next((t for t in state.tasks if t.id == "task_17"), None)
    if compliance_task and compliance_task.status == "done":
        base_score = min(1.0, base_score + 0.03)

    # Bonus: completed vendor integration despite +3 effort delay (day 12)
    vendor_task = next((t for t in state.tasks if t.id == "task_9"), None)
    if vendor_task and vendor_task.status == "done":
        base_score = min(1.0, base_score + 0.02)

    # Bonus/Penalty: production hotfix (day 7, deadline day 10)
    hotfix_task = next((t for t in state.tasks if t.id == "task_16"), None)
    if hotfix_task:
        if hotfix_task.status == "done":
            # Bonus for handling the production incident
            base_score = min(1.0, base_score + 0.03)
        else:
            # Penalty for failing to resolve production incident
            base_score = max(0.0, base_score - 0.08)

    # Extra penalty for high average burnout at the end, on top of the base
    # team-health component (deliberate; see the module docstring)
    avg_burnout = (
        sum(e.burnout for e in state.employees) / len(state.employees) if state.employees else 0
    )
    if avg_burnout > BURNOUT_PENALTY_THRESHOLD:
        penalty = (avg_burnout - BURNOUT_PENALTY_THRESHOLD) * BURNOUT_PENALTY_RATE
        base_score = max(0.0, base_score - penalty)

    return max(0.0, min(1.0, base_score))
