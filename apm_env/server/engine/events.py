"""
Scheduled scenario events, risks and employee availability.

Each scheduled event type has a handler in EVENT_HANDLERS. A handler takes
the environment and the event dict and applies the event's effect for the
current day. tasks/validation.py checks every event of a scenario at reset
(type and fields), and its EVENT_TYPES lists the same types as
EVENT_HANDLERS.

An event's "message" is optional: a handler that reports the event falls
back to a default message built from the event's fields.
"""

from typing import Any, Callable, Dict, List, Optional

from ...models import RiskState, TaskState
from ...tasks.risks import linked_risk_id
from .base import EngineState


def _message(event: Dict[str, Any], default: str) -> str:
    """The event's own message, or ``default`` if it has none."""
    return event.get("message") or default


def _employee_unavailable(env: "EventsMixin", event: Dict[str, Any]) -> None:
    """Take an employee off work for event["duration"] days, starting today."""
    ps = env._project
    emp_id = event["employee_id"]
    duration = event["duration"]
    emp = env._employees_by_id().get(emp_id)
    if emp is None:
        return
    emp.available = False
    emp.unavailable_until = ps.day + duration
    # Unassign from current task and clear the assignment state, so they come
    # back idle (and recover) unless given new work
    if emp.assigned_task_id:
        task = env._tasks_by_id().get(emp.assigned_task_id)
        if task is not None:
            task.assigned_employees = [e for e in task.assigned_employees if e != emp_id]
        emp.assigned_task_id = None
    emp.workload = 0.0
    emp.days_on_current_task = 0
    env._messages.append(
        _message(event, f"{emp.name or emp.id} is unavailable for {duration} days")
    )


def _task_effort_increase(env: "EventsMixin", event: Dict[str, Any]) -> None:
    """Add event["effort_increase"] to an unfinished task's remaining effort."""
    # Looked up per event: an earlier add_task today may have added the task
    task = env._tasks_by_id().get(event["task_id"])
    if task is not None and task.status != "done":
        task.remaining_effort += event["effort_increase"]
        default = (
            f"Task '{task.name or task.id}' needs more effort than estimated "
            f"(+{event['effort_increase']:g} effort)"
        )
        if env.PARTIAL_OBSERVABILITY:
            # The increase in the task's observed units; the event's own
            # message may state the true amount, so it isn't used
            shown = event["effort_increase"] * env._observed_effort_factor(task.id)
            default = (
                f"Task '{task.name or task.id}' needs more effort than estimated "
                f"(about +{shown:.1f} effort)"
            )
            event = {**event, "message": None}
        env._messages.append(_message(event, default))


def _add_task(env: "EventsMixin", event: Dict[str, Any]) -> None:
    """Add event["task"] (a TaskState or its dict) to the project."""
    ps = env._project
    new_task_data = event["task"]
    new_task = TaskState(**new_task_data) if isinstance(new_task_data, dict) else new_task_data
    # A buy-vs-build alternative cancelled before this task arrived was already
    # stripped from existing tasks' dependencies; strip it here too so it can't
    # block the new task forever.
    cancelled = {t.id for t in ps.tasks if t.status == "cancelled"}
    new_task.dependencies = [d for d in new_task.dependencies if d not in cancelled]
    ps.tasks.append(new_task)
    env._messages.append(_message(event, f"New task added: '{new_task.name or new_task.id}'"))


def _burnout_check(env: "EventsMixin", event: Dict[str, Any]) -> None:
    """
    Slow down employees with the affected skills if team burnout is too high.

    A timed effect: when average burnout exceeds event["threshold"], every
    employee with one of event["affected_skills"] works at
    event["productivity_penalty"] x their normal productivity on this day and
    the next duration - 1 days, then recovers (see
    _refresh_productivity_modifiers). duration defaults to
    BURNOUT_CHECK_DEFAULT_DURATION.
    """
    ps = env._project
    avg_burnout = sum(e.burnout for e in ps.employees) / len(ps.employees) if ps.employees else 0
    if avg_burnout <= event["threshold"]:
        return
    affected_skills = event["affected_skills"]
    penalty = event["productivity_penalty"]
    duration = event.get("duration", env.BURNOUT_CHECK_DEFAULT_DURATION)
    for emp in ps.employees:
        if any(skill in emp.skills for skill in affected_skills):
            env._productivity_penalties.append(
                {
                    "employee_id": emp.id,
                    "factor": penalty,
                    "until_day": ps.day + duration,
                }
            )
    message = _message(event, "High team burnout is reducing productivity")
    env._messages.append(f"{message} (for {duration} days)")


def mitigated_event(event: Dict[str, Any], impact: float) -> Optional[Dict[str, Any]]:
    """
    The event as it happens when its risk was mitigated, or None if it doesn't.

    ``impact`` (RISK_MITIGATION_IMPACT) is the share of the impact that
    remains, applied per event type:

    - employee_unavailable: duration x impact, rounded down (0 days: no absence)
    - task_effort_increase: effort_increase x impact
    - add_task: the new task's effort (original and remaining) x impact
    - burnout_check: the slowdown (1 - productivity_penalty) x impact

    An impact of 0 prevents every event. The event's own message describes
    the full impact, so it is dropped and the handler's default message,
    built from the scaled fields, is used instead.
    """
    if impact <= 0:
        return None
    scaled: Dict[str, Any] = {**event, "message": None}
    event_type = event["type"]
    if event_type == "employee_unavailable":
        duration = int(event["duration"] * impact)
        if duration <= 0:
            return None
        scaled["duration"] = duration
    elif event_type == "task_effort_increase":
        scaled["effort_increase"] = event["effort_increase"] * impact
    elif event_type == "add_task":
        task = event["task"]
        task_data = task.model_dump() if isinstance(task, TaskState) else dict(task)
        task_data["original_effort"] = task_data["original_effort"] * impact
        task_data["remaining_effort"] = task_data["remaining_effort"] * impact
        scaled["task"] = task_data
    elif event_type == "burnout_check":
        scaled["productivity_penalty"] = 1 - (1 - event["productivity_penalty"]) * impact
    return scaled


EventHandler = Callable[["EventsMixin", Dict[str, Any]], None]

# Scheduled event type -> handler. Keep in sync with tasks/validation.py's
# EVENT_TYPES (tests/test_events.py checks it).
EVENT_HANDLERS: Dict[str, EventHandler] = {
    "employee_unavailable": _employee_unavailable,
    "task_effort_increase": _task_effort_increase,
    "add_task": _add_task,
    "burnout_check": _burnout_check,
}


class EventsMixin(EngineState):
    """Scheduled scenario events, risks and employee availability."""

    def _process_scheduled_events(self) -> None:
        """
        Process any scheduled events for the current day, in scenario order.

        By default every event fires on its day, and the risks due today are
        marked triggered once an event fires. With STOCHASTIC_RISKS, the
        risks due today are drawn first (_draw_risks), and an event linked to
        a risk (tasks/risks.py) fires only if its risk happened; events linked
        to no risk always fire. With RISK_MITIGATION, an event linked to a
        mitigated risk happens with reduced impact, or not at all
        (mitigated_event).

        Raises:
            ValueError: If an event has a type with no handler in
                EVENT_HANDLERS (validate_scenario rejects these at reset).
        """
        ps = self._project
        events = self._task_config.get("scheduled_events", [])
        stochastic = self.STOCHASTIC_RISKS
        if stochastic:
            self._draw_risks()
        risks_by_id: Dict[str, RiskState] = {}
        for known in ps.risks:
            risks_by_id.setdefault(known.id, known)

        for event in events:
            if event["day"] != ps.day:
                continue

            event_type = event["type"]
            handler = EVENT_HANDLERS.get(event_type)
            if handler is None:
                raise ValueError(
                    f"Unknown scheduled event type '{event_type}' on day {event['day']}; "
                    f"known types: {', '.join(EVENT_HANDLERS)}"
                )
            risk_id = linked_risk_id(event, ps.risks)
            if stochastic and risk_id is not None and not self._risk_outcomes.get(risk_id, False):
                continue  # Its risk didn't happen
            risk = risks_by_id.get(risk_id) if risk_id is not None else None
            if self.RISK_MITIGATION and risk is not None and risk.mitigated:
                happening = mitigated_event(event, self.RISK_MITIGATION_IMPACT)
                label = risk.name or risk.id
                if happening is None:
                    self._messages.append(
                        f"Mitigation of risk '{label}' prevented its {event_type} event"
                    )
                else:
                    handler(self, happening)
                    self._messages.append(f"Mitigation of risk '{label}' reduced its impact")
            else:
                handler(self, event)

            if not stochastic:
                # Mark associated risk as triggered
                for due in ps.risks:
                    if due.trigger_day == ps.day and not due.triggered:
                        due.triggered = True

    def _process_mitigations(self, risk_ids: List[str]) -> None:
        """
        Mitigate the requested risks (ProjectAction.mitigate_risks).

        Only with RISK_MITIGATION; otherwise any request is refused at no
        cost. Each accepted risk costs RISK_MITIGATION_COST from the budget
        and is marked mitigated, so its linked events happen with reduced
        impact (see mitigated_event); it earns no reward. A risk can be
        mitigated once, before its trigger_day (today's events have already
        happened), if a scheduled event is linked to it and the remaining
        budget covers the cost. Mitigation doesn't change whether a
        stochastic risk happens. Rejections are reported in the message.
        """
        if not risk_ids:
            return
        if not self.RISK_MITIGATION:
            self._messages.append(
                "Risk mitigation is not enabled in this scenario - request refused"
            )
            return
        ps = self._project
        risks_by_id: Dict[str, RiskState] = {}
        for known in ps.risks:
            risks_by_id.setdefault(known.id, known)
        linked = {
            linked_risk_id(event, ps.risks)
            for event in self._task_config.get("scheduled_events", [])
        }
        cost = self.RISK_MITIGATION_COST
        mitigated: List[str] = []
        rejections: List[str] = []
        for risk_id in risk_ids:
            risk = risks_by_id.get(risk_id)
            if self.PARTIAL_OBSERVABILITY and risk is not None and not risk.triggered:
                risk = None  # Hidden: indistinguishable from an unknown id
            reason = None
            if risk is None:
                reason = "unknown risk"
            elif risk.mitigated:
                reason = "already mitigated"
            elif risk.trigger_day is None:
                reason = "it has no trigger day"
            elif risk.triggered or ps.day >= risk.trigger_day:
                reason = "too late: its trigger day has come"
            elif risk_id not in linked:
                reason = "no scheduled event is linked to it"
            elif ps.budget_total - ps.budget_spent < cost:
                reason = "not enough budget"
            if risk is None or reason is not None:
                entry = f"{risk_id} ({reason})"
                if entry not in rejections:
                    rejections.append(entry)
                continue
            risk.mitigated = True
            ps.budget_spent += cost
            mitigated.append(risk_id)

        if mitigated:
            self._messages.append(
                f"Mitigated risk(s): {', '.join(mitigated)} (${cost * len(mitigated):,.0f})"
            )
        if rejections:
            self._messages.append("Mitigation rejected: " + "; ".join(rejections))

    def _draw_risks(self) -> None:
        """
        Decide whether each risk due today happens (stochastic risks only).

        Every risk is drawn exactly once, on its trigger_day, in scenario
        order, from the risks random stream: it happens if a uniform draw in
        [0, 1) is below its probability (so 1.0 always happens and 0.0 never
        does). The draws don't depend on the agent's actions, so a scenario's
        outcomes are the same in every episode.
        """
        ps = self._project
        for risk in ps.risks:
            if risk.trigger_day != ps.day or risk.id in self._risk_outcomes:
                continue
            happened = self._risk_rng.random() < risk.probability
            self._risk_outcomes[risk.id] = happened
            if happened:
                risk.triggered = True
            elif not self.PARTIAL_OBSERVABILITY:
                # Under partial observability a risk stays hidden unless it happens
                self._messages.append(f"Risk '{risk.name or risk.id}' did not materialize")

    def _return_employees(self) -> None:
        """
        Make employees available again once their absence is over.

        An employee with unavailable_until = d is away up to and including
        day d - 1 and works again on day d, so an "unavailable for N days"
        event starting on day s costs exactly days s .. s + N - 1. Runs at the
        end of the step so the observation already shows them as available.
        """
        ps = self._project
        for emp in ps.employees:
            if emp.unavailable_until is not None and ps.day + 1 >= emp.unavailable_until:
                emp.available = True
                emp.unavailable_until = None
