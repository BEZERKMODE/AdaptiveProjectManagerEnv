"""
Stakeholder satisfaction.

By default the project has one implicit stakeholder who tracks the
scenario's critical path. A scenario may instead define several stakeholders
(ProjectState.stakeholders), each with weights over the tasks they care
about: each one's satisfaction moves with their own progress by the same
daily rule, and the project's stakeholder_satisfaction, which the grader
uses, is their influence-weighted mean (aggregate_satisfaction).
"""

from typing import List, Mapping, Optional

from ...models import StakeholderState, TaskState
from .base import EngineState


def aggregate_satisfaction(stakeholders: List[StakeholderState]) -> float:
    """The stakeholders' satisfaction, averaged with their influence as weights."""
    total = sum(s.influence for s in stakeholders)
    if total <= 0:
        return 1.0
    return sum(s.influence * s.satisfaction for s in stakeholders) / total


def _moved(satisfaction: float, actual: float, expected: float) -> float:
    """One day's update: +0.02 (up to 1) on schedule, else -0.1 x the gap (down to 0)."""
    if actual >= expected:
        return min(1.0, satisfaction + 0.02)
    return max(0.0, satisfaction - (expected - actual) * 0.1)


class StakeholdersMixin(EngineState):
    """Stakeholder satisfaction."""

    def _stakeholder_progress(self, stakeholder: Optional[StakeholderState] = None) -> float:
        """
        Delivered share of the work stakeholders track, weighted by effort.

        Without ``stakeholder`` (the single implicit stakeholder),
        stakeholders track the scenario's critical path
        (original_is_critical_path, so tasks the agent escalated don't join
        it) and judge it by the effort delivered: done tasks'
        original_effort over all in-scope critical tasks' original_effort. A
        scenario without critical-path tasks is judged on all in-scope tasks
        the same way.

        For a defined stakeholder, each task they weight counts its weight
        x original_effort; tasks not yet in the project (added later by an
        event) don't count until they are. 1.0 if there is nothing to track.

        Cancelled alternatives are out of scope; deferred and dropped tasks
        count as undelivered.
        """
        scope = [t for t in self._project.tasks if t.in_scope]
        if stakeholder is None:
            tracked = [t for t in scope if t.original_is_critical_path] or scope
            weights = {t.id: 1.0 for t in tracked}
        else:
            tracked = [t for t in scope if t.id in stakeholder.tasks]
            weights = stakeholder.tasks
        return self._weighted_delivery(tracked, weights)

    @staticmethod
    def _weighted_delivery(tasks: List[TaskState], weights: Mapping[str, float]) -> float:
        total = sum(weights[t.id] * t.original_effort for t in tasks)
        if total <= 0:
            return 1.0
        done = sum(weights[t.id] * t.original_effort for t in tasks if t.status == "done")
        return done / total

    def _lower_satisfaction(self, amount: float, task_id: Optional[str] = None) -> None:
        """
        Lower stakeholder satisfaction by ``amount`` (not below 0).

        ``task_id`` names the task the loss is about (a scope cut), if any.
        With defined stakeholders the loss falls on each stakeholder who
        weights that task (on all of them if none does, or if there is no
        task), and the project's satisfaction is re-aggregated.
        """
        ps = self._project
        if not ps.stakeholders:
            ps.stakeholder_satisfaction = max(0.0, ps.stakeholder_satisfaction - amount)
            return
        affected = [s for s in ps.stakeholders if task_id is not None and task_id in s.tasks]
        for stakeholder in affected or ps.stakeholders:
            stakeholder.satisfaction = max(0.0, stakeholder.satisfaction - amount)
        ps.stakeholder_satisfaction = aggregate_satisfaction(ps.stakeholders)

    def _schedule_share(self, day: int) -> float:
        """
        Share of the schedule used by the end of ``day``: day / total_days.

        With weekends, stakeholders count working days only: working days
        up to ``day`` over the working days up to total_days.
        """
        ps = self._project
        if not self.WEEKENDS:
            return day / ps.total_days
        total = self._working_days(ps.total_days)
        return self._working_days(day) / total if total > 0 else 1.0

    def _update_stakeholder_satisfaction(self, day: Optional[int] = None) -> None:
        """
        Move stakeholder satisfaction with progress against the schedule.

        Expected progress is the share of the timeline used (day / total_days,
        for today unless ``day`` is given; with weekends, in working days, see
        _schedule_share); actual progress is
        _stakeholder_progress(). On or ahead of schedule satisfaction rises by
        0.02 (up to 1.0); behind it, it falls by 0.1 x the gap. With defined
        stakeholders each one is updated against their own progress, and the
        project's satisfaction is their influence-weighted mean.
        """
        ps = self._project
        if day is None:
            day = ps.day
        expected_progress = self._schedule_share(day)

        if ps.stakeholders:
            for stakeholder in ps.stakeholders:
                stakeholder.satisfaction = _moved(
                    stakeholder.satisfaction,
                    self._stakeholder_progress(stakeholder),
                    expected_progress,
                )
            ps.stakeholder_satisfaction = aggregate_satisfaction(ps.stakeholders)
            return

        ps.stakeholder_satisfaction = _moved(
            ps.stakeholder_satisfaction, self._stakeholder_progress(), expected_progress
        )
