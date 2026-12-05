"""Work quality and bugs that escape at release (optional quality_tracking)."""

from typing import Any, Dict, List, Optional

from ...graders.base_grader import QUALITY_WEIGHT
from ...models import EmployeeState, TaskState
from ...tasks.skills import skill_match
from .base import EngineState, stream_rng


class QualityMixin(EngineState):
    """
    Work quality and bugs that escape at release (QUALITY_TRACKING).

    Each day of work on a task has a quality from 0 to 1 (_day_quality); a
    task's quality, set when it is done, is the average over its days,
    weighted by the work done each day. At release (the end of the episode)
    every done task escapes a bug with probability (1 - quality) x
    QUALITY_BUG_RATE, and the quality score is the share of the delivered
    effort that shipped clean. The grader includes it in the final score
    (graders/base_grader.py, QUALITY_WEIGHT).
    """

    def _day_quality(self, task: TaskState, employees_by_id: Dict[str, EmployeeState]) -> float:
        """
        The quality of today's work on a task.

        Each available worker's quality is their skill match for the task
        (1 exact, 0.5 related, scaled by proficiency; tasks/skills.py), x
        QUALITY_BURNOUT_FACTOR if they are above
        BURNOUT_PRODUCTIVITY_THRESHOLD (tired work). The task's is their
        mean, x QUALITY_OVERTIME_FACTOR on an overtime day (rushed work);
        with 2+ workers, review recovers QUALITY_PAIR_BONUS of what is
        missing: q + (1 - q) x bonus.
        """
        scores: List[float] = []
        for emp_id in task.assigned_employees:
            emp = employees_by_id.get(emp_id)
            if emp is None or not emp.available:
                continue
            score = skill_match(task.required_skill, emp.skills, emp.skill_levels)
            if emp.burnout > self.BURNOUT_PRODUCTIVITY_THRESHOLD:
                score *= self.QUALITY_BURNOUT_FACTOR
            scores.append(score)
        if not scores:
            return 1.0
        quality = sum(scores) / len(scores)
        if self._project.overtime_active:
            quality *= self.QUALITY_OVERTIME_FACTOR
        if len(scores) >= 2:
            quality += (1.0 - quality) * self.QUALITY_PAIR_BONUS
        return max(0.0, min(1.0, quality))

    def _record_quality(
        self, task: TaskState, work: float, employees_by_id: Dict[str, EmployeeState]
    ) -> None:
        """Add today's work on the task, at today's quality, to its running average."""
        if work <= 0:
            return
        totals = self._quality_work.setdefault(task.id, [0.0, 0.0])
        totals[0] += self._day_quality(task, employees_by_id) * work
        totals[1] += work

    def _finish_quality(self, task: TaskState) -> None:
        """Set a task's quality when it is done: its work-weighted daily average."""
        weighted, work = self._quality_work.get(task.id, (0.0, 0.0))
        task.quality = weighted / work if work > 0 else 1.0

    def _work_quality(self) -> Optional[float]:
        """
        Quality of the work delivered so far, weighted by original effort; None if none.

        Under partial observability the weights are the observed effort
        estimates, so the report reveals no true effort.
        """
        done = [t for t in self._project.tasks if t.status == "done" and t.quality is not None]
        weights = [t.original_effort * self._observed_effort_factor(t.id) for t in done]
        effort = sum(weights)
        if not done or effort <= 0:
            return None
        return sum((t.quality or 0.0) * w for t, w in zip(done, weights)) / effort

    def _release(self) -> None:
        """
        Ship the delivered work and find the bugs that escaped (once, at the end).

        Each done task escapes a bug with probability (1 - quality) x
        QUALITY_BUG_RATE. Its draw is one uniform number from its own random
        stream ("escaped_bug:<task id>", seeded from the scenario seed), so
        it doesn't depend on the order of the tasks or on other draws, and
        better quality never produces more bugs. The quality score is the
        delivered original effort without an escaped bug over all delivered
        original effort (0 if nothing was delivered).
        """
        ps = self._project
        seed = self._task_config["seed"]
        done = [t for t in ps.tasks if t.status == "done" and t.quality is not None]
        escaped: List[str] = []
        for task in done:
            chance = min(1.0, (1.0 - (task.quality or 0.0)) * self.QUALITY_BUG_RATE)
            if stream_rng(seed, f"escaped_bug:{task.id}").random() < chance:
                escaped.append(task.id)
        delivered = sum(t.original_effort for t in done)
        clean = sum(t.original_effort for t in done if t.id not in escaped)
        ps.escaped_bugs = escaped
        ps.quality_score = clean / delivered if delivered > 0 else 0.0
        if escaped:
            self._messages.append(
                f"Release: {len(escaped)} bug(s) escaped to production in "
                f"{', '.join(escaped)}; quality score {ps.quality_score:.2f}"
            )
        else:
            self._messages.append(f"Release: no bugs escaped; quality score {ps.quality_score:.2f}")

    def _quality_report(self) -> Optional[Dict[str, Any]]:
        """The observation's quality field (None when QUALITY_TRACKING is off)."""
        if not self.QUALITY_TRACKING:
            return None
        ps = self._project
        report: Dict[str, Any] = {"work_quality": self._work_quality()}
        if ps.quality_score is not None:
            report.update(
                escaped_bugs=list(ps.escaped_bugs),
                quality_score=ps.quality_score,
                quality_weight=QUALITY_WEIGHT,
            )
        return report
