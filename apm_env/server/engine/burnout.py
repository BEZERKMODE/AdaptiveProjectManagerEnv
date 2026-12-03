"""Daily burnout accumulation and recovery, and days off."""

from typing import List

from .base import EngineState


class BurnoutMixin(EngineState):
    """Daily burnout accumulation and recovery, and days off."""

    def _process_rest(self, employee_ids: List[str]) -> None:
        """
        Give the listed employees today off (ProjectAction.rest).

        A rested employee is unavailable for today only: they do no work, and
        assignments for them are rejected, but they keep their current task
        (and its ramp-up progress) and are back tomorrow. They are still paid
        (_daily_running_cost) and recover REST_RECOVERY_RATE burnout instead
        of the idle rate (_update_burnout). A day off earns no reward; its
        cost is the day's lost work. Unknown and already unavailable
        employees are rejected, with the reason in the message.
        """
        if not employee_ids:
            return
        ps = self._project
        employees_by_id = self._employees_by_id()
        rested: List[str] = []
        rejections: List[str] = []
        for emp_id in employee_ids:
            emp = employees_by_id.get(emp_id)
            reason = None
            if emp is None:
                reason = "unknown employee"
            elif emp_id in self._resting:
                continue  # Listed twice
            elif not emp.available:
                reason = "employee unavailable"
            if emp is None or reason is not None:
                entry = f"{emp_id} ({reason})"
                if entry not in rejections:
                    rejections.append(entry)
                continue
            emp.available = False
            emp.unavailable_until = ps.day + 1  # Back tomorrow (_return_employees)
            self._resting.add(emp_id)
            rested.append(emp_id)

        if rested:
            self._messages.append(f"Day off today: {', '.join(rested)}")
        if rejections:
            self._messages.append("Rest rejected: " + "; ".join(rejections))

    def _update_burnout(self) -> None:
        """
        Update burnout levels for all employees.

        A day off (ProjectAction.rest) and a weekend day (weekends option)
        recover REST_RECOVERY_RATE for everyone at work; time away recovers
        BURNOUT_RECOVERY_RATE; otherwise work adds burnout and idleness
        recovers BURNOUT_RECOVERY_RATE.
        """
        ps = self._project
        weekend = self._is_weekend()

        for emp in ps.employees:
            if emp.id in self._resting or (weekend and emp.available):
                # A day off given by the agent, or a weekend: the rest rate
                emp.burnout = max(0.0, emp.burnout - self.REST_RECOVERY_RATE)
                continue

            if not emp.available:
                # Time away (sick leave, emergencies) is rest: recover at the rest rate.
                emp.burnout = max(0.0, emp.burnout - self.BURNOUT_RECOVERY_RATE)
                continue

            # Calculate recovery (1 if not working, 0 if working)
            recovery = 1.0 if emp.assigned_task_id is None else 0.0

            # Update burnout
            delta = self.BURNOUT_WORK_RATE * emp.workload - self.BURNOUT_RECOVERY_RATE * recovery

            # Additional burnout from overtime
            if ps.overtime_active and emp.assigned_task_id:
                delta += self.BURNOUT_OVERTIME_RATE

            emp.burnout = max(0.0, min(1.0, emp.burnout + delta))
