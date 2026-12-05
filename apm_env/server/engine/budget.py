"""Daily running costs."""

from typing import Optional

from .base import EngineState
from .contingency import CONTRACTOR_ID


class BudgetMixin(EngineState):
    """Daily running costs."""

    def _update_budget(self) -> None:
        """Charge today's running costs (see _daily_running_cost)."""
        ps = self._project
        ps.budget_spent += self._daily_running_cost(overtime=ps.overtime_active)

    def _daily_running_cost(self, overtime: bool, day: Optional[int] = None) -> float:
        """
        One day's running costs with the current team.

        Staff cost is per available employee: each is charged
        daily_burn_rate / (scenario team size), so a full team costs exactly the
        scenario's daily_burn_rate and the shipped budgets keep their meaning,
        while days an employee is away (sick, poached) aren't charged; a day
        off given with ProjectAction.rest is paid. The contractor costs a flat
        50% of daily_burn_rate per day, and overtime adds a 30% premium on
        the day's cost of the staff at work. A weekend day (``day``, default
        today; weekends option) costs WEEKEND_COST_SHARE of that.
        """
        ps = self._project
        daily_rate = float(self._task_config.get("daily_burn_rate", 3000.0))
        team_size = max(1, len(self._task_config.get("employees", [])))
        per_employee_rate = daily_rate / team_size

        active_staff = sum(1 for e in ps.employees if e.available and e.id != CONTRACTOR_ID)
        resting_staff = sum(
            1 for e in ps.employees if e.id in self._resting and e.id != CONTRACTOR_ID
        )
        contractor_active = any(
            e.id == CONTRACTOR_ID and (e.available or e.id in self._resting) for e in ps.employees
        )

        staff_cost = per_employee_rate * active_staff
        cost = staff_cost + per_employee_rate * resting_staff

        # Extra cost for contractor
        if contractor_active:
            cost += daily_rate * 0.5  # 50% premium

        # Extra cost for overtime
        if overtime:
            cost += staff_cost * 0.3  # 30% overtime premium
        if self._is_weekend(day):
            cost *= self.WEEKEND_COST_SHARE
        return cost
