"""Task status helpers: dependencies, blocked status and deadlines."""

from typing import Dict, List, Optional

from .base import EngineState

try:
    from ...models import TaskState
except ImportError:
    from models import TaskState


class TaskStatusMixin(EngineState):
    """Task status helpers: dependencies, blocked status and deadlines."""

    def _is_overdue(self, task: TaskState) -> bool:
        """
        True if the task's deadline has passed and it is still unresolved.

        The deadline is the task's deadline_day, or for critical-path tasks
        without one, the project deadline (total_days). A deadline of day d
        has passed once day d has been worked (ps.day > d). Tasks without a
        deadline that aren't on the critical path are never overdue.
        """
        ps = self._project_state
        deadline = task.deadline_day
        if deadline is None and task.is_critical_path:
            deadline = ps.total_days
        return deadline is not None and ps.day > deadline and not task.is_resolved

    def _has_unmet_dependencies(
        self, task: TaskState, tasks_by_id: Optional[Dict[str, TaskState]] = None
    ) -> bool:
        """
        Check if task has unmet dependencies (unknown dependency IDs are ignored).

        Callers checking many tasks can pass a prebuilt tasks_by_id index.
        """
        if tasks_by_id is None:
            tasks_by_id = self._tasks_by_id()
        for dep_id in task.dependencies:
            dep_task = tasks_by_id.get(dep_id)
            if dep_task and dep_task.status != "done":
                return True
        return False

    def _sync_blocked_statuses(self) -> List[str]:
        """
        Keep not-yet-started tasks' status in line with their dependencies.

        A "todo" or "blocked" task becomes "blocked" while it has unmet
        dependencies and "todo" once it has none. Started, resolved and
        deferred tasks (in_progress, done, cancelled, deferred) are left alone.

        Returns:
            IDs of tasks that went from blocked to todo.
        """
        unblocked = []
        tasks_by_id = self._tasks_by_id()
        for task in self._project_state.tasks:
            if task.status not in ("todo", "blocked"):
                continue
            is_blocked = self._has_unmet_dependencies(task, tasks_by_id)
            if task.status == "blocked" and not is_blocked:
                unblocked.append(task.id)
            task.status = "blocked" if is_blocked else "todo"
        return unblocked
