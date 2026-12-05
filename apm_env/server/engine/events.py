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

from typing import Any, Callable, Dict

from ...models import TaskState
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
        env._messages.append(
            _message(
                event,
                f"Task '{task.name or task.id}' needs more effort than estimated "
                f"(+{event['effort_increase']:g} effort)",
            )
        )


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
        to no risk always fire.

        Raises:
            ValueError: If an event has a type with no handler in
                EVENT_HANDLERS (validate_scenario rejects these at reset).
        """
        ps = self._project
        events = self._task_config.get("scheduled_events", [])
        stochastic = self.STOCHASTIC_RISKS
        if stochastic:
            self._draw_risks()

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
            if stochastic:
                risk_id = linked_risk_id(event, ps.risks)
                if risk_id is not None and not self._risk_outcomes.get(risk_id, False):
                    continue  # Its risk didn't happen
            handler(self, event)

            if not stochastic:
                # Mark associated risk as triggered
                for risk in ps.risks:
                    if risk.trigger_day == ps.day and not risk.triggered:
                        risk.triggered = True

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
            else:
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
