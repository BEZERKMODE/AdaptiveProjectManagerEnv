"""Build the agent's observation from the project state."""

from typing import TYPE_CHECKING, Any, Dict, Optional

from ...graders import GRADER_REGISTRY, SCORING_VERSION
from ...models import EmployeeState, ProjectObservation, RiskState, StakeholderState, TaskState
from .base import EngineState


class ObservationMixin(EngineState):
    """Build the agent's observation from the project state."""

    if TYPE_CHECKING:
        # Defined by QualityMixin.
        def _quality_report(self) -> Optional[Dict[str, Any]]: ...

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
            tasks=[TaskState(**t.model_dump()) for t in ps.tasks],
            employees=[EmployeeState(**e.model_dump()) for e in ps.employees],
            risks=[RiskState(**r.model_dump()) for r in ps.risks],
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
