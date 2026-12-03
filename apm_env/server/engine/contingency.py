"""
Contingency actions (overtime, contractor, deferral, funding), and the
contractor's arrival and release.

Each value of ProjectAction.contingency_action has a handler in
CONTINGENCY_HANDLERS. A handler takes the environment and applies the
action's effect for the current day.
"""

from typing import Callable, Dict

from ...models import EmployeeState
from .base import EngineState


def _no_contingency(env: "ContingencyMixin") -> None:
    """No contingency action this day."""


def _request_overtime(env: "ContingencyMixin") -> None:
    """Work overtime today: more productivity, but more burnout and cost."""
    if env._is_weekend():
        env._messages.append("No work on a weekend - overtime request refused")
        return
    # Overtime increases productivity (see _refresh_productivity_modifiers)
    # but also burnout and cost
    env._project.overtime_active = True
    env._messages.append("Overtime requested - productivity +20%, burnout increases faster")


CONTRACTOR_ID = "contractor_1"


def _new_contractor(env: "ContingencyMixin") -> EmployeeState:
    """The contractor, with the scenario's contractor skills."""
    skills = env._task_config.get("contractor_skills", env.CONTRACTOR_SKILLS)
    return EmployeeState(
        id=CONTRACTOR_ID,
        name="Contractor",
        skills=list(skills),
        available=True,
        workload=0.0,
        burnout=0.0,
        base_productivity=env.CONTRACTOR_PRODUCTIVITY,
        productivity_modifier=env.CONTRACTOR_PRODUCTIVITY,
    )


def _hire_contractor(env: "ContingencyMixin") -> None:
    """
    Hire a contractor (once per episode).

    The one-time fee (2 x daily_burn_rate) is paid at once. With no
    CONTRACTOR_LEAD_TIME (the default) the contractor joins the team today;
    otherwise they join at the start of day today + CONTRACTOR_LEAD_TIME
    (_contractor_arrives) and cost nothing per day until then.
    """
    ps = env._project
    if ps.contractor_hired:
        return
    ps.contractor_hired = True
    # Contractors cost more
    ps.budget_spent += env._task_config.get("daily_burn_rate", 3000) * 2
    lead_time = env.CONTRACTOR_LEAD_TIME
    if lead_time > 0:
        ps.contractor_arrival_day = ps.day + lead_time
        env._messages.append(
            f"Contractor hired - starts on day {ps.contractor_arrival_day} "
            f"({lead_time}-day lead time); the fee is paid now"
        )
        return
    ps.employees.append(_new_contractor(env))
    env._messages.append("Contractor hired - adds flexibility but increases costs")


def _defer_low_priority_work(env: "ContingencyMixin") -> None:
    """Defer every unfinished low-priority task for good (once per episode)."""
    ps = env._project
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
    ps = env._project
    if not ps.emergency_funding_used:
        ps.emergency_funding_used = True
        ps.budget_total += env.EMERGENCY_FUNDING_AMOUNT
        # Every stakeholder pays for it (see StakeholdersMixin._lower_satisfaction)
        env._lower_satisfaction(env.EMERGENCY_FUNDING_SATISFACTION_COST)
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

    def _contractor_arrives(self) -> None:
        """A contractor hired with a lead time joins the team on their arrival day."""
        ps = self._project
        if ps.contractor_arrival_day is None or ps.day < ps.contractor_arrival_day:
            return
        ps.contractor_arrival_day = None
        ps.employees.append(_new_contractor(self))
        self._messages.append("Contractor arrived and can be assigned from today")

    def _process_release(self, release: bool) -> None:
        """
        Let the contractor go (ProjectAction.release_contractor).

        Only with CONTRACTOR_RELEASE; otherwise the request is refused at no
        cost. The contractor leaves the team at once: they are taken off
        their task and out of the employee list, so they neither work nor
        cost anything from today, and stop counting toward team burnout. A
        contractor who hasn't arrived yet doesn't come. The hiring fee isn't
        refunded, and no contractor can be hired again (hiring stays once
        per episode). Release earns no reward.
        """
        if not release:
            return
        if not self.CONTRACTOR_RELEASE:
            self._messages.append(
                "Releasing the contractor is not enabled in this scenario - request refused"
            )
            return
        ps = self._project
        if ps.contractor_arrival_day is not None:
            ps.contractor_arrival_day = None
            ps.contractor_released = True
            self._messages.append("Contractor released before starting; the fee is not refunded")
            return
        contractor = self._employees_by_id().get(CONTRACTOR_ID)
        if contractor is None:
            self._messages.append("Release refused - no contractor on the team")
            return
        if contractor.assigned_task_id is not None:
            task = self._tasks_by_id().get(contractor.assigned_task_id)
            if task is not None:
                task.assigned_employees = [e for e in task.assigned_employees if e != CONTRACTOR_ID]
        ps.employees = [e for e in ps.employees if e.id != CONTRACTOR_ID]
        ps.contractor_released = True
        self._messages.append("Contractor released - their daily cost stops")

    def _apply_contingency(self, contingency: str) -> None:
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
