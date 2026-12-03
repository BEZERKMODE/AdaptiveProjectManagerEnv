"""The rule-based baseline policy (formerly inference.get_heuristic_action)."""

from typing import Dict, List, Optional, Set

from ..models import Assignment, EmployeeState, ProjectAction, ProjectObservation, TaskState
from ..tasks.skills import EXACT_MATCH, skill_match
from .base import Contingency, Policy

PRIORITY_ORDER: Dict[str, int] = {"critical": 0, "high": 1, "medium": 2, "low": 3}

# Burnout at which an employee is rested (given no new work), unless the
# critical path would otherwise stand still. The same 0.6 is where the step
# reward's burnout penalty starts; work adds 0.15 a day and rest only takes
# off 0.05, so letting people run on toward 0.8 (half speed) and 0.9 (when the
# whole team is there, collapse) is expensive to undo.
REST_BURNOUT = 0.6
# Overtime adds burnout on top of work: only request it for a fresh team.
OVERTIME_MAX_AVERAGE_BURNOUT = 0.3


def heuristic_action(
    tasks: List[TaskState],
    employees: List[EmployeeState],
    day: int,
    days_remaining: int,
    average_burnout: float,
) -> ProjectAction:
    """
    The heuristic policy's action for one day.

    Strategy:
    - Prioritize tasks that unblock the most downstream work
    - Assign the best skill-matching available employee (skill_match: exact
      skill 10 points, related skill 5); someone with neither skill
      contributes nothing and only burns out, so is never assigned
    - A task that already has workers only takes another exact-skill
      employee (a partial helper adds coordination tax for little gain)
    - Also reassign employees on low/medium-priority work when higher-priority
      work needs their exact skill
    - Burnout: rest employees at REST_BURNOUT or above (no new work) unless the
      critical path would otherwise stand still, and never make the
      assignment that would leave the whole available team working at that
      level (the road to a burnout collapse)
    - Use contingency actions based on the schedule gap; overtime only for a
      fresh team (average below OVERTIME_MAX_AVERAGE_BURNOUT, nobody rested)
    """
    assignments: List[Assignment] = []
    assigned_emp_ids: Set[str] = set()

    # How many unfinished tasks depend on each task
    task_map = {t.id: t for t in tasks}
    downstream_count: Dict[str, int] = {}
    for t in tasks:
        downstream_count[t.id] = sum(
            1 for other in tasks if t.id in other.dependencies and other.status != "done"
        )

    # Workable tasks: not finished, cancelled, deferred, dropped or blocked, with their
    # dependencies done (or already in progress)
    available_tasks: List[TaskState] = []
    for t in tasks:
        if t.status in ["done", "cancelled", "deferred", "dropped", "blocked"]:
            continue
        deps_met = all(
            (dep := task_map.get(dep_id)) is not None and dep.status == "done"
            for dep_id in t.dependencies
        )
        if deps_met or t.status == "in_progress":
            available_tasks.append(t)

    # Priority first, then critical path, then downstream unlock value, then
    # the least remaining effort
    available_tasks.sort(
        key=lambda t: (
            PRIORITY_ORDER.get(t.priority, 4),
            not t.is_critical_path,
            -downstream_count.get(t.id, 0),
            t.remaining_effort,
        )
    )

    # Available employees: unassigned first, then those on lower-priority work
    unassigned_employees = [e for e in employees if e.available and e.assigned_task_id is None]

    # Employees on an in-progress low/medium-priority task are reassignable if
    # higher-priority work needs their exact skill
    reassignable_employees: List[EmployeeState] = []
    for e in employees:
        if not e.available or e.assigned_task_id is None:
            continue
        current_task = task_map.get(e.assigned_task_id)
        if (
            current_task
            and current_task.priority in ["low", "medium"]
            and current_task.status == "in_progress"
        ):
            has_better_work = any(
                skill_match(t.required_skill, e.skills) == EXACT_MATCH
                and PRIORITY_ORDER.get(t.priority, 4) < PRIORITY_ORDER.get(current_task.priority, 4)
                for t in available_tasks
                if t.id != e.assigned_task_id
            )
            if has_better_work:
                reassignable_employees.append(e)

    all_available = unassigned_employees + reassignable_employees

    # Whether anyone is already working on the critical path
    critical_path_staffed = any(
        t.is_critical_path and t.assigned_employees for t in available_tasks
    )
    on_duty = [e for e in employees if e.available]
    working = {e.id for e in on_duty if e.assigned_task_id is not None}

    for task in available_tasks:
        if not all_available:
            break

        best_emp: Optional[EmployeeState] = None
        best_score: float = -1

        for emp in all_available:
            if emp.id in assigned_emp_ids:
                continue
            match = skill_match(task.required_skill, emp.skills)
            if match == 0:
                continue
            if task.assigned_employees and match < EXACT_MATCH:
                continue
            if emp.burnout >= REST_BURNOUT and not (
                task.is_critical_path and not critical_path_staffed
            ):
                continue
            # 10 for the exact skill, 5 for a related one
            score = 10 * match

            # Prefer less burned out employees
            score -= emp.burnout * 5

            # Bonus for unblocking downstream tasks
            score += downstream_count.get(task.id, 0) * 2

            if score > best_score:
                best_score = score
                best_emp = emp

        if best_emp and best_score >= 0:
            # Collapse guard: keep at least one available employee who is
            # either resting or below REST_BURNOUT
            busy = working | assigned_emp_ids | {best_emp.id}
            if all(e.id in busy and e.burnout >= REST_BURNOUT for e in on_duty):
                continue
            assignments.append(Assignment(employee_id=best_emp.id, task_id=task.id))
            assigned_emp_ids.add(best_emp.id)
            if task.is_critical_path:
                critical_path_staffed = True

    # Contingency from the schedule gap on the critical path
    contingency: Contingency = "none"
    critical_tasks = [t for t in tasks if t.is_critical_path]
    critical_done = sum(1 for t in critical_tasks if t.status == "done")
    critical_total = len(critical_tasks)

    expected_progress = day / (day + days_remaining) if days_remaining > 0 else 1.0
    actual_progress = critical_done / critical_total if critical_total > 0 else 1.0

    if actual_progress < expected_progress - 0.2:
        # Behind schedule
        fresh_team = average_burnout < OVERTIME_MAX_AVERAGE_BURNOUT and all(
            e.burnout < REST_BURNOUT for e in employees
        )
        if fresh_team:
            contingency = "request_overtime"
        elif len(employees) < 5:
            contingency = "hire_contractor"
        else:
            contingency = "defer_low_priority_work"

    return ProjectAction(
        assignments=assignments,
        reprioritized_tasks=[],
        contingency_action=contingency,
    )


class HeuristicPolicy(Policy):
    """The rule-based baseline: see heuristic_action. Deterministic and stateless."""

    name = "heuristic"

    def act(self, observation: ProjectObservation) -> ProjectAction:
        return heuristic_action(
            tasks=observation.tasks,
            employees=observation.employees,
            day=observation.day,
            days_remaining=observation.days_remaining,
            average_burnout=observation.average_burnout,
        )
