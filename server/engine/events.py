"""Scheduled scenario events and employee availability."""

from .base import EngineState

try:
    from ...models import TaskState
except ImportError:
    from models import TaskState


class EventsMixin(EngineState):
    """Scheduled scenario events and employee availability."""

    def _process_scheduled_events(self):
        """Process any scheduled events for the current day."""
        ps = self._project_state
        events = self._task_config.get("scheduled_events", [])

        for event in events:
            if event["day"] != ps.day:
                continue

            event_type = event["type"]

            if event_type == "employee_unavailable":
                emp_id = event["employee_id"]
                duration = event["duration"]
                emp = self._employees_by_id().get(emp_id)
                if emp is not None:
                    emp.available = False
                    emp.unavailable_until = ps.day + duration
                    # Unassign from current task and clear the assignment
                    # state, so they come back idle (and recover) unless
                    # given new work
                    if emp.assigned_task_id:
                        task = self._tasks_by_id().get(emp.assigned_task_id)
                        if task is not None:
                            task.assigned_employees = [
                                e for e in task.assigned_employees if e != emp_id
                            ]
                        emp.assigned_task_id = None
                    emp.workload = 0.0
                    emp.days_on_current_task = 0
                    self._messages.append(event["message"])

            elif event_type == "task_effort_increase":
                task_id = event["task_id"]
                increase = event["effort_increase"]
                # Looked up per event: an earlier add_task today may have added it
                task = self._tasks_by_id().get(task_id)
                if task is not None and task.status != "done":
                    task.remaining_effort += increase
                    self._messages.append(event["message"])

            elif event_type == "add_task":
                new_task_data = event["task"]
                new_task = (
                    TaskState(**new_task_data) if isinstance(new_task_data, dict) else new_task_data
                )
                # A buy-vs-build alternative cancelled before this task arrived was
                # already stripped from existing tasks' dependencies; strip it here
                # too so it can't block the new task forever.
                cancelled = {t.id for t in ps.tasks if t.status == "cancelled"}
                new_task.dependencies = [d for d in new_task.dependencies if d not in cancelled]
                ps.tasks.append(new_task)
                self._messages.append(event["message"])

            elif event_type == "burnout_check":
                threshold = event["threshold"]
                avg_burnout = (
                    sum(e.burnout for e in ps.employees) / len(ps.employees) if ps.employees else 0
                )
                if avg_burnout > threshold:
                    # A timed effect: affected employees work at `penalty` x their
                    # normal productivity on this day and the next duration - 1
                    # days, then recover (see _refresh_productivity_modifiers).
                    affected_skills = event["affected_skills"]
                    penalty = event["productivity_penalty"]
                    duration = event.get("duration", self.BURNOUT_CHECK_DEFAULT_DURATION)
                    for emp in ps.employees:
                        if any(skill in emp.skills for skill in affected_skills):
                            self._productivity_penalties.append(
                                {
                                    "employee_id": emp.id,
                                    "factor": penalty,
                                    "until_day": ps.day + duration,
                                }
                            )
                    self._messages.append(f"{event['message']} (for {duration} days)")

            # Mark associated risk as triggered
            for risk in ps.risks:
                if risk.trigger_day == ps.day and not risk.triggered:
                    risk.triggered = True

    def _return_employees(self):
        """
        Make employees available again once their absence is over.

        An employee with unavailable_until = d is away up to and including
        day d - 1 and works again on day d, so an "unavailable for N days"
        event starting on day s costs exactly days s .. s + N - 1. Runs at the
        end of the step so the observation already shows them as available.
        """
        ps = self._project_state
        for emp in ps.employees:
            if emp.unavailable_until is not None and ps.day + 1 >= emp.unavailable_until:
                emp.available = True
                emp.unavailable_until = None
