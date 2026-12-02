"""Daily burnout accumulation and recovery."""

from .base import EngineState


class BurnoutMixin(EngineState):
    """Daily burnout accumulation and recovery."""

    def _update_burnout(self) -> None:
        """Update burnout levels for all employees."""
        ps = self._project

        for emp in ps.employees:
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
