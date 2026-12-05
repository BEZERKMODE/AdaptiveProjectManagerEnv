"""The shaped step reward."""

from collections import deque
from typing import Dict, List, Optional, Tuple

from ...models import TaskState
from .base import EngineState


class RewardsMixin(EngineState):
    """The shaped step reward."""

    def _count_downstream_blocked(self, completed_task_id: str) -> int:
        """
        Count how many tasks are transitively blocked by a given task.

        If completing task_1 unblocks task_3, which in turn would unblock task_5,
        then downstream count for task_1 = 2.

        This drives the critical path bonus: clearing a deep blocker is worth
        more than completing a leaf task.
        """
        # Reverse dependency edges: task id -> tasks that depend on it
        dependents: Dict[str, List[TaskState]] = {}
        for task in self._project.tasks:
            for dep_id in task.dependencies:
                dependents.setdefault(dep_id, []).append(task)

        count = 0
        queue = deque([completed_task_id])
        visited = {completed_task_id}

        while queue:
            current_id = queue.popleft()
            for task in dependents.get(current_id, ()):
                if task.id in visited or task.is_resolved:
                    continue
                count += 1
                visited.add(task.id)
                queue.append(task.id)

        return count

    def _calculate_reward(
        self,
        newly_completed: List[str],
        newly_unblocked: List[str],
        accepted_assignments: Dict[str, str],
        prev_assignments: Dict[str, Optional[str]],
    ) -> Tuple[float, Dict[str, float]]:
        """
        Calculate the raw (unscaled) step reward; see _scale_reward.

        Assignment-based terms only look at accepted_assignments (see
        _process_assignments): rejected and repeated assignments earn nothing,
        and neither does restating an employee's standing assignment.

        raw_reward = sum of the components (penalties are negative):
            completion          = 5 * completed critical tasks + 2 * other completed tasks
            unblock             = 1 * newly unblocked tasks
            critical_path_bonus = 1.5 * downstream tasks of each completed task
            skill_match         = 0.5 * accepted exact-skill assignments that change
                                  the employee's task (prev_assignments)
            time_cost           = -0.25
            overdue             = -3 * overdue critical-path tasks (see _is_overdue)
            burnout             = -(avg_burnout - 0.6) * 2 when avg_burnout > 0.6
            reassignment        = -0.5 * accepted moves off an in-progress task
            terminal_score      = 0 here; step() sets it on the final step
                                  (_terminal_reward)

        Returns:
            (raw_reward, breakdown), where breakdown maps every name in
            REWARD_COMPONENTS to its value and raw_reward is their sum.
        """
        ps = self._project
        breakdown = dict.fromkeys(self.REWARD_COMPONENTS, 0.0)
        tasks_by_id = self._tasks_by_id()
        employees_by_id = self._employees_by_id()

        # Reward for completed tasks, by the scenario's own priority and
        # critical flag (escalating a task doesn't make it worth more)
        for task_id in newly_completed:
            task = tasks_by_id.get(task_id)
            if task:
                if task.original_is_critical_path or task.original_priority == "critical":
                    breakdown["completion"] += self.REWARD_CRITICAL_TASK
                else:
                    breakdown["completion"] += self.REWARD_NORMAL_TASK

        # Reward for unblocked tasks (flat per unblock)
        breakdown["unblock"] = self.REWARD_UNBLOCK * len(newly_unblocked)

        # Critical path bonus: reward completing tasks that unblock downstream work
        for task_id in newly_completed:
            downstream = self._count_downstream_blocked(task_id)
            if downstream > 0:
                breakdown["critical_path_bonus"] += self.REWARD_CRITICAL_PATH_BONUS * downstream

        # Reward for good skill matches, once per accepted assignment that
        # changes what the employee works on (a new task, or work for an idle
        # employee). Restating a standing assignment earns nothing.
        skill_match_count = 0
        for emp_id, task_id in accepted_assignments.items():
            if prev_assignments.get(emp_id) == task_id:
                continue
            emp = employees_by_id.get(emp_id)
            task = tasks_by_id.get(task_id)
            if emp and task and task.required_skill in emp.skills:
                skill_match_count += 1
        breakdown["skill_match"] = self.REWARD_SKILL_MATCH * skill_match_count

        # Base cost per step
        breakdown["time_cost"] = -self.PENALTY_TIME_COST

        # Penalty for critical-path tasks past their deadline (same rule as the
        # observation's overdue_tasks)
        overdue_critical = sum(1 for t in ps.tasks if t.is_critical_path and self._is_overdue(t))
        breakdown["overdue"] = -self.PENALTY_OVERDUE_CRITICAL * overdue_critical

        # Burnout penalty
        avg_burnout = (
            sum(e.burnout for e in ps.employees) / len(ps.employees) if ps.employees else 0
        )
        if avg_burnout > self.PENALTY_BURNOUT_THRESHOLD:
            breakdown["burnout"] = (
                -(avg_burnout - self.PENALTY_BURNOUT_THRESHOLD) * self.PENALTY_BURNOUT_MULTIPLIER
            )

        # Reassignment penalty: once per employee whose accepted assignment
        # moved them off a task that is still in progress
        reassignment_count = 0
        for emp_id, task_id in accepted_assignments.items():
            prev_task = prev_assignments.get(emp_id)
            if prev_task and prev_task != task_id:
                # Check if previous task is still in progress
                prev_task_obj = tasks_by_id.get(prev_task)
                if prev_task_obj and prev_task_obj.status == "in_progress":
                    reassignment_count += 1
        breakdown["reassignment"] = -self.PENALTY_REASSIGNMENT * reassignment_count

        # Normalise -0.0 to 0.0 so the reported breakdown reads cleanly
        breakdown = {name: value + 0.0 for name, value in breakdown.items()}
        return sum(breakdown.values()), breakdown

    def _terminal_reward(self) -> float:
        """
        The final step's terminal reward: REWARD_TERMINAL_SCORE x final score (raw).

        The dense components shape behaviour day by day but don't add up to
        the grader's verdict (a policy can collect more of them while scoring
        lower). Paying the final score at the end makes the episode return
        follow it.
        """
        return self.REWARD_TERMINAL_SCORE * self._grade()

    def _scale_reward(self, raw_reward: float, terminal: float = 0.0) -> float:
        """
        Map a raw step reward to the reward the agent receives.

        reward = clip((raw_reward - terminal) / F, -1, 1) + terminal / F, with
        F = REWARD_NORMALIZE_FACTOR: the dense part is scaled and clipped, the
        terminal part (only on the final step) is scaled but not clipped, so
        the clip never flattens differences in the final score. Every step's
        reward is in [-1, 1] except the final one, which can reach
        1 + REWARD_TERMINAL_SCORE / F. The raw value is also reported
        (observation.raw_reward) so nothing is lost even if the clip fires.
        """
        factor = self.REWARD_NORMALIZE_FACTOR
        return max(-1.0, min(1.0, (raw_reward - terminal) / factor)) + terminal / factor
