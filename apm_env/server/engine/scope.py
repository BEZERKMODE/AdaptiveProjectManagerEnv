"""Scope negotiation: cutting unfinished tasks out of the project (optional)."""

from typing import Dict, List, Optional

from .base import EngineState

# Share of the full satisfaction cost a cut costs, by the task's original
# priority: the grader's completion weights (critical 4, high 3, medium 2,
# low 1) over the critical weight.
SCOPE_CUT_PRIORITY_SHARE: Dict[Optional[str], float] = {
    "critical": 1.0,
    "high": 0.75,
    "medium": 0.5,
    "low": 0.25,
}


class ScopeMixin(EngineState):
    """Scope negotiation: cutting unfinished tasks out of the project (optional)."""

    def _delivered_share(self, task_id: str, remaining: float) -> float:
        """Share of a task's work already done: done / (done + remaining), 0 if none."""
        done = self._work_done.get(task_id, 0.0)
        total = done + max(0.0, remaining)
        return done / total if total > 0 and done > 0 else 0.0

    def _process_scope_cuts(self, task_ids: List[str]) -> None:
        """
        Negotiate the listed tasks out of the scope (ProjectAction.cut_scope).

        Only with SCOPE_NEGOTIATION; otherwise any request is refused at no
        cost. A task can be cut if it is unresolved, not on the critical path
        (stakeholders don't negotiate it away; escalated tasks count) and no
        unresolved task depends on it, so a cut never strands or skips other
        work. The cut task becomes "dropped": no further work, its employees
        are freed, and it counts as undelivered (it stays in scope with no
        completion credit, like a deferred task). If work was already done
        on it, the cut is a split: the work done is delivered and only the
        undelivered share costs.

        Each cut costs stakeholder satisfaction: SCOPE_CUT_SATISFACTION_COST
        x the priority share (SCOPE_CUT_PRIORITY_SHARE, by the scenario's
        original priority) x the undelivered share of the task. It earns no
        reward. Rejections are reported in the message.
        """
        if not task_ids:
            return
        if not self.SCOPE_NEGOTIATION:
            self._messages.append(
                "Scope negotiation is not enabled in this scenario - request refused"
            )
            return
        ps = self._project
        tasks_by_id = self._tasks_by_id()
        employees_by_id = self._employees_by_id()
        cut: List[str] = []
        rejections: List[str] = []
        for task_id in task_ids:
            task = tasks_by_id.get(task_id)
            reason = None
            if task is None:
                reason = "unknown task"
            elif task.is_resolved:
                reason = f"task is {task.status}"
            elif task.is_critical_path:
                reason = "task is on the critical path"
            else:
                dependents = [
                    other.id
                    for other in ps.tasks
                    if task_id in other.dependencies and not other.is_resolved
                ]
                if dependents:
                    reason = f"tasks depend on it: {', '.join(dependents)}"
            if task is None or reason is not None:
                entry = f"{task_id} ({reason})"
                if entry not in rejections:
                    rejections.append(entry)
                continue

            delivered = self._delivered_share(task.id, task.remaining_effort)
            cost = (
                self.SCOPE_CUT_SATISFACTION_COST
                * SCOPE_CUT_PRIORITY_SHARE.get(task.original_priority, 0.25)
                * (1.0 - delivered)
            )
            self._lower_satisfaction(cost, task_id=task.id)
            task.status = "dropped"
            for emp_id in task.assigned_employees:
                emp = employees_by_id.get(emp_id)
                if emp is not None:
                    emp.assigned_task_id = None
                    emp.workload = 0.0
                    emp.days_on_current_task = 0
            task.assigned_employees = []
            if delivered > 0 and self.PARTIAL_OBSERVABILITY:
                # The delivered share would reveal the true remaining effort
                cut.append(f"{task.id} (split: the work done is delivered, the rest dropped)")
            elif delivered > 0:
                cut.append(
                    f"{task.id} (split: {delivered:.0%} delivered, the rest dropped; "
                    f"satisfaction -{cost:.3f})"
                )
            else:
                cut.append(f"{task.id} (dropped; satisfaction -{cost:.3f})")

        if cut:
            self._messages.append("Scope cut: " + "; ".join(cut))
        if rejections:
            self._messages.append("Scope cut rejected: " + "; ".join(rejections))
