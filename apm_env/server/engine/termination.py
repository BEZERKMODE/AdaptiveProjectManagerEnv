"""End-of-episode checks, and settling the days a failed project leaves unused."""

from typing import TYPE_CHECKING, Optional

from .base import EngineState


class TerminationMixin(EngineState):
    """End-of-episode checks."""

    if TYPE_CHECKING:
        # Defined by BudgetMixin and StakeholdersMixin.
        def _daily_running_cost(self, overtime: bool, day: Optional[int] = None) -> float: ...

        def _update_stakeholder_satisfaction(self, day: Optional[int] = None) -> None: ...

    def _check_termination(self) -> None:
        """
        Check if episode should terminate.

        All tasks resolved or the deadline reached ends the episode as it
        stands. A failure (budget exhausted, team burnout collapse, deadlock,
        stall) ends it early, and the days it leaves unused are settled first
        (_settle_remaining_days), so failing early never grades better than
        failing late.
        """
        ps = self._project

        # Check if all tasks are resolved (done, cancelled as the losing
        # alternative, or deferred by the agent)
        all_done = all(t.is_resolved for t in ps.tasks)
        if all_done:
            self._done = True
            deferred = sum(1 for t in ps.tasks if t.status == "deferred")
            dropped = sum(1 for t in ps.tasks if t.status == "dropped")
            if deferred and not dropped:
                self._messages.append(
                    f"All remaining work completed; {deferred} deferred task(s) left undelivered."
                )
            elif dropped:
                left = f"{deferred} deferred and " if deferred else ""
                self._messages.append(
                    f"All remaining work completed; {left}{dropped} dropped task(s) "
                    "left undelivered."
                )
            else:
                self._messages.append("All tasks completed!")
            return

        # Check if deadline reached
        if ps.day >= ps.total_days:
            self._done = True
            self._messages.append(f"Deadline reached on day {ps.day}.")
            return

        # Check if budget exhausted
        if ps.budget_spent >= ps.budget_total:
            self._done = True
            self._messages.append("Budget exhausted.")
            self._settle_remaining_days("budget_exhausted")
            return

        # Check if all available employees are burned out beyond recovery
        available_emps = [e for e in ps.employees if e.available]
        if available_emps and all(
            e.burnout >= self.BURNOUT_COLLAPSE_THRESHOLD for e in available_emps
        ):
            self._done = True
            self._messages.append(
                "Team burnout collapse: all available employees are critically burned out. "
                "Project cannot continue."
            )
            self._settle_remaining_days("burnout_collapse")
            return

        # Check for deadlock: unresolved tasks remain (all_done returned above) but
        # every one of them is blocked. Resolved tasks (done, cancelled, deferred)
        # don't count.
        remaining_tasks = [t for t in ps.tasks if not t.is_resolved]
        tasks_by_id = self._tasks_by_id()
        workable_tasks = [
            t
            for t in ps.tasks
            if t.status in ("todo", "in_progress")
            and not self._has_unmet_dependencies(t, tasks_by_id)
        ]
        available_workers = [e for e in ps.employees if e.available]

        if all(t.status == "blocked" for t in remaining_tasks):
            # All unresolved tasks are blocked — deadlock
            self._done = True
            self._messages.append(
                "Project deadlock: all remaining tasks are blocked with no path to resolution."
            )
            self._settle_remaining_days("deadlock")
            return

        if not workable_tasks and not available_workers:
            # No one can work and nothing can be worked on
            self._done = True
            self._messages.append("Project stalled: no available employees and no workable tasks.")
            self._settle_remaining_days("stall")
            return

    def _settle_remaining_days(self, reason: str) -> None:
        """
        Run out the clock on a project that failed before its deadline.

        A failure ends the episode early, and grading that state as it stands
        would reward failing sooner: fewer days of running costs and of
        stakeholders watching the project fall behind. So every remaining day
        up to total_days is settled as a day with no progress: the current
        team's running costs are charged (staff and an already-hired
        contractor, no overtime premium) and stakeholder satisfaction is
        updated against the schedule. Burnout stays as it is: a collapsed
        team gets no recovery credit, and no scheduled events happen.

        The project's day stays the day it failed (the episode did end then);
        ps.settled_days records the settled days, which the grader counts as
        used, so a failure earns no early-finish bonus. The settlement is
        reported in self._settlement (the observation's `settlement`) and the
        final message.
        """
        ps = self._project
        days = max(0, ps.total_days - ps.day)
        satisfaction_before = ps.stakeholder_satisfaction
        cost = 0.0
        for offset in range(1, days + 1):
            day_cost = self._daily_running_cost(overtime=False, day=ps.day + offset)
            ps.budget_spent += day_cost
            cost += day_cost
            self._update_stakeholder_satisfaction(day=ps.day + offset)
        ps.settled_days = days
        self._settlement = {
            "reason": reason,
            "days": days,
            "cost": cost,
            "satisfaction_before": satisfaction_before,
            "satisfaction_after": ps.stakeholder_satisfaction,
        }
        if days:
            self._messages.append(
                f"Settled the {days} remaining day(s) to the deadline with no progress: "
                f"${cost:,.0f} running costs, stakeholder satisfaction "
                f"{satisfaction_before:.2f} -> {ps.stakeholder_satisfaction:.2f}."
            )
