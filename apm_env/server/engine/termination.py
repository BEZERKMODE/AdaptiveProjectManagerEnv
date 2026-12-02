"""End-of-episode checks."""

from .base import EngineState


class TerminationMixin(EngineState):
    """End-of-episode checks."""

    def _check_termination(self) -> None:
        """Check if episode should terminate."""
        ps = self._project

        # Check if all tasks are resolved (done, cancelled as the losing
        # alternative, or deferred by the agent)
        all_done = all(t.is_resolved for t in ps.tasks)
        if all_done:
            self._done = True
            deferred = sum(1 for t in ps.tasks if t.status == "deferred")
            if deferred:
                self._messages.append(
                    f"All remaining work completed; {deferred} deferred task(s) left undelivered."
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
            return

        if not workable_tasks and not available_workers:
            # No one can work and nothing can be worked on
            self._done = True
            self._messages.append("Project stalled: no available employees and no workable tasks.")
            return
