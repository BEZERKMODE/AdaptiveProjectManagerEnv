"""
Build the agent's observation from the project state.

With PARTIAL_OBSERVABILITY the observation shows each task's effort (original
and remaining) as a noisy estimate, x a fixed per-task factor
(EngineState._observed_effort_factor), computes project_completion from those
estimates, and lists only the risks that have happened. The project state,
the reward and the grader keep using the true values.
"""

from typing import TYPE_CHECKING, Any, Dict, List, Optional

from ...graders import GRADER_REGISTRY, SCORING_VERSION
from ...models import EmployeeState, ProjectObservation, RiskState, StakeholderState, TaskState
from .base import EngineState


class ObservationMixin(EngineState):
    """Build the agent's observation from the project state."""

    if TYPE_CHECKING:
        # Defined by QualityMixin.
        def _quality_report(self) -> Optional[Dict[str, Any]]: ...

    def _observed_task(self, task: TaskState) -> TaskState:
        """The task as the agent sees it (a copy; effort estimates under partial observability)."""
        # A copy that shares nothing mutable (only the two list fields are
        # mutable); much cheaper than re-validating a dump (plan #118).
        observed = task.model_copy(
            update={
                "assigned_employees": list(task.assigned_employees),
                "dependencies": list(task.dependencies),
            }
        )
        if self.PARTIAL_OBSERVABILITY:
            factor = self._observed_effort_factor(task.id)
            observed.original_effort = task.original_effort * factor
            observed.remaining_effort = task.remaining_effort * factor
        return observed

    def _observed_risks(self) -> List[RiskState]:
        """
        The risks the agent sees (copies).

        All of them, or under partial observability only those that have
        happened, without their scenario-written impact text (which may state
        a true effort figure; the event's message reports what happened).
        """
        if not self.PARTIAL_OBSERVABILITY:
            return [r.model_copy() for r in self._project.risks]
        return [r.model_copy(update={"impact": ""}) for r in self._project.risks if r.triggered]

    def _grade(self) -> float:
        """The scenario grader's score for the current project state."""
        ps = self._project
        grader = GRADER_REGISTRY.get(ps.task_id, GRADER_REGISTRY["easy"])
        return grader(ps)

    def _create_observation(
        self,
        reward: float = 0.0,
        raw_reward: float = 0.0,
        reward_breakdown: Optional[Dict[str, float]] = None,
    ) -> ProjectObservation:
        """
        Create an observation from the current state.

        Observations not produced by a working step (reset, or stepping a
        finished episode) report a zero reward with an all-zero breakdown.
        """
        if reward_breakdown is None:
            reward_breakdown = dict.fromkeys(self.REWARD_COMPONENTS, 0.0)
        ps = self._project

        # Calculate derived values. Cancelled tasks (the buy-vs-build alternative
        # not taken) are out of scope and left out of the progress totals.
        scope = [t for t in ps.tasks if t.in_scope]
        if self.PARTIAL_OBSERVABILITY:
            # From the estimates the agent sees, so it reveals no true effort
            estimates = {
                t.id: t.original_effort * self._observed_effort_factor(t.id) for t in scope
            }
            total_effort = sum(estimates.values())
            completed_effort = sum(estimates[t.id] for t in scope if t.status == "done")
        else:
            total_effort = sum(t.original_effort for t in scope)
            completed_effort = sum(t.original_effort for t in scope if t.status == "done")
        project_completion = completed_effort / total_effort if total_effort > 0 else 0.0

        blocked_tasks = sum(1 for t in ps.tasks if t.status == "blocked")
        overdue_tasks = sum(1 for t in ps.tasks if self._is_overdue(t))

        avg_burnout = (
            sum(e.burnout for e in ps.employees) / len(ps.employees) if ps.employees else 0.0
        )

        # Critical path progress
        critical_tasks = [t for t in scope if t.is_critical_path]
        if critical_tasks:
            critical_done = sum(1 for t in critical_tasks if t.status == "done")
            critical_progress = critical_done / len(critical_tasks)
        else:
            critical_progress = 1.0

        message = " | ".join(self._messages) if self._messages else "Day progressed normally."

        # Compute final score if done. Every observation names the scoring
        # rules it was produced under, so results stay comparable.
        info: Dict[str, Any] = {
            "scoring_version": SCORING_VERSION,
            "raw_reward": raw_reward,
            "reward_breakdown": dict(reward_breakdown),
        }
        computed_final_score = None
        if self._done:
            computed_final_score = self._grade()
            info["final_score"] = computed_final_score
            if self._settlement is not None:
                info["settlement"] = dict(self._settlement)

        return ProjectObservation(
            day=ps.day,
            days_remaining=ps.total_days - ps.day,
            budget_remaining=ps.budget_total - ps.budget_spent,
            project_completion=project_completion,
            blocked_tasks=blocked_tasks,
            overdue_tasks=overdue_tasks,
            average_burnout=avg_burnout,
            tasks=[self._observed_task(t) for t in ps.tasks],
            employees=[EmployeeState(**e.model_dump()) for e in ps.employees],
            risks=self._observed_risks(),
            stakeholders=[StakeholderState(**s.model_dump()) for s in ps.stakeholders],
            message=message,
            critical_path_progress=critical_progress,
            done=self._done,
            reward=reward,
            raw_reward=raw_reward,
            reward_breakdown=dict(reward_breakdown),
            metadata=info,
            final_score=computed_final_score,  # Direct field for serialization
            settlement=dict(self._settlement) if self._settlement is not None else None,
            scoring_version=SCORING_VERSION,  # Survives HTTP, unlike metadata
            quality=self._quality_report(),
        )
