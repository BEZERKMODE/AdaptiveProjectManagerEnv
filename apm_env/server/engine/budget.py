"""Daily running costs."""

from .base import EngineState


class BudgetMixin(EngineState):
    """Daily running costs."""

    def _update_budget(self) -> None:
        """
        Charge today's running costs.

        Staff cost is per available employee: each is charged
        daily_burn_rate / (scenario team size), so a full team costs exactly the
        scenario's daily_burn_rate and the shipped budgets keep their meaning,
        while days an employee is away (sick, poached) aren't charged. The
        contractor costs a flat 50% of daily_burn_rate per day, and overtime
        adds a 30% premium on today's staff cost.
        """
        ps = self._project
        daily_rate = self._task_config.get("daily_burn_rate", 3000.0)
        team_size = max(1, len(self._task_config.get("employees", [])))
        per_employee_rate = daily_rate / team_size

        active_staff = sum(1 for e in ps.employees if e.available and e.id != "contractor_1")
        contractor_active = any(e.id == "contractor_1" and e.available for e in ps.employees)

        staff_cost = per_employee_rate * active_staff
        ps.budget_spent += staff_cost

        # Extra cost for contractor
        if contractor_active:
            ps.budget_spent += daily_rate * 0.5  # 50% premium

        # Extra cost for overtime
        if ps.overtime_active:
            ps.budget_spent += staff_cost * 0.3  # 30% overtime premium
