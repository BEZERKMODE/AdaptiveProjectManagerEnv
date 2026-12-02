"""
Contingency actions (overtime, contractor, deferral, funding).

Each value of ProjectAction.contingency_action has a handler in
CONTINGENCY_HANDLERS. A handler takes the environment and applies the
action's effect for the current day.
"""

from typing import Callable, Dict

from .base import EngineState

try:
    from ...models import EmployeeState
except ImportError:
    from models import EmployeeState


def _no_contingency(env: "ContingencyMixin") -> None:
    """No contingency action this day."""


def _request_overtime(env: "ContingencyMixin") -> None:
    """Work overtime today: more productivity, but more burnout and cost."""
    # Overtime increases productivity (see _refresh_productivity_modifiers)
    # but also burnout and cost
    env._project_state.overtime_active = True
    env._messages.append("Overtime requested - productivity +20%, burnout increases faster")


def _hire_contractor(env: "ContingencyMixin") -> None:
    """Add a contractor to the team (once per episode)."""
    ps = env._project_state
    if ps.contractor_hired:
        return
    ps.contractor_hired = True
    # Add a contractor with the scenario's contractor skills
    skills = env._task_config.get("contractor_skills", env.CONTRACTOR_SKILLS)
    contractor = EmployeeState(
        id="contractor_1",
        name="Contractor",
        skills=list(skills),
        available=True,
        workload=0.0,
        burnout=0.0,
        base_productivity=env.CONTRACTOR_PRODUCTIVITY,
        productivity_modifier=env.CONTRACTOR_PRODUCTIVITY,
    )
    ps.employees.append(contractor)
    # Contractors cost more
    ps.budget_spent += env._task_config.get("daily_burn_rate", 3000) * 2
    env._messages.append("Contractor hired - adds flexibility but increases costs")


def _defer_low_priority_work(env: "ContingencyMixin") -> None:
    """Defer every unfinished low-priority task for good (once per episode)."""
    ps = env._project_state
    if ps.low_priority_deferred:
        return
    ps.low_priority_deferred = True
    employees_by_id = env._employees_by_id()
    for task in ps.tasks:
        if task.priority == "low" and task.status in ("todo", "blocked", "in_progress"):
            # "deferred" is terminal: unblocking and assignment leave it alone.
            task.status = "deferred"
            # Remove any assignments and free the employees
            for emp_id in task.assigned_employees:
                emp = employees_by_id.get(emp_id)
                if emp is not None:
                    emp.assigned_task_id = None
                    emp.workload = 0.0
                    emp.days_on_current_task = 0
            task.assigned_employees = []
    env._messages.append("Low priority work deferred to focus on critical tasks")


def _request_emergency_funding(env: "ContingencyMixin") -> None:
    """
    Inject emergency budget (once per episode).

    A one-time budget injection at a permanent cost to stakeholder
    satisfaction; later requests are refused at no cost.
    """
    ps = env._project_state
    if not ps.emergency_funding_used:
        ps.emergency_funding_used = True
        ps.budget_total += env.EMERGENCY_FUNDING_AMOUNT
        ps.stakeholder_satisfaction = max(
            0.0, ps.stakeholder_satisfaction - env.EMERGENCY_FUNDING_SATISFACTION_COST
        )
        env._messages.append(
            "Emergency funding requested - Budget +$20k, but Stakeholders are unhappy!"
        )
    else:
        env._messages.append("Emergency funding already used this episode - request refused")


ContingencyHandler = Callable[["ContingencyMixin"], None]

# ProjectAction.contingency_action value -> handler. Keep in sync with the
# Literal in models.py (tests/test_contingency.py checks it).
CONTINGENCY_HANDLERS: Dict[str, ContingencyHandler] = {
    "none": _no_contingency,
    "request_overtime": _request_overtime,
    "hire_contractor": _hire_contractor,
    "defer_low_priority_work": _defer_low_priority_work,
    "request_emergency_funding": _request_emergency_funding,
}


class ContingencyMixin(EngineState):
    """Contingency actions (overtime, contractor, deferral, funding)."""

    def _apply_contingency(self, contingency: str):
        """
        Apply contingency action effects.

        Raises:
            ValueError: If the action has no handler in CONTINGENCY_HANDLERS
                (ProjectAction only accepts known actions).
        """
        handler = CONTINGENCY_HANDLERS.get(contingency)
        if handler is None:
            raise ValueError(
                f"Unknown contingency action '{contingency}'; "
                f"known actions: {', '.join(CONTINGENCY_HANDLERS)}"
            )
        handler(self)
