"""Contingency actions (overtime, contractor, deferral, funding)."""

from .base import EngineState

try:
    from ...models import EmployeeState
except ImportError:
    from models import EmployeeState


class ContingencyMixin(EngineState):
    """Contingency actions (overtime, contractor, deferral, funding)."""

    def _apply_contingency(self, contingency: str):
        """Apply contingency action effects."""
        ps = self._project_state

        if contingency == "request_overtime":
            # Overtime increases productivity (see _refresh_productivity_modifiers)
            # but also burnout and cost
            ps.overtime_active = True
            self._messages.append(
                "Overtime requested - productivity +20%, burnout increases faster"
            )

        elif contingency == "hire_contractor":
            if not ps.contractor_hired:
                ps.contractor_hired = True
                # Add a contractor with the scenario's contractor skills
                skills = self._task_config.get("contractor_skills", self.CONTRACTOR_SKILLS)
                contractor = EmployeeState(
                    id="contractor_1",
                    name="Contractor",
                    skills=list(skills),
                    available=True,
                    workload=0.0,
                    burnout=0.0,
                    base_productivity=self.CONTRACTOR_PRODUCTIVITY,
                    productivity_modifier=self.CONTRACTOR_PRODUCTIVITY,
                )
                ps.employees.append(contractor)
                # Contractors cost more
                ps.budget_spent += self._task_config.get("daily_burn_rate", 3000) * 2
                self._messages.append("Contractor hired - adds flexibility but increases costs")

        elif contingency == "defer_low_priority_work":
            if not ps.low_priority_deferred:
                ps.low_priority_deferred = True
                employees_by_id = self._employees_by_id()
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
                self._messages.append("Low priority work deferred to focus on critical tasks")

        elif contingency == "request_emergency_funding":
            # One-time budget injection at a permanent cost to stakeholder
            # satisfaction; later requests are refused at no cost.
            if not ps.emergency_funding_used:
                ps.emergency_funding_used = True
                ps.budget_total += self.EMERGENCY_FUNDING_AMOUNT
                ps.stakeholder_satisfaction = max(
                    0.0, ps.stakeholder_satisfaction - self.EMERGENCY_FUNDING_SATISFACTION_COST
                )
                self._messages.append(
                    "Emergency funding requested - Budget +$20k, but Stakeholders are unhappy!"
                )
            else:
                self._messages.append(
                    "Emergency funding already used this episode - request refused"
                )
