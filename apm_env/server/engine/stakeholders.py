"""Stakeholder satisfaction."""

from typing import Optional

from .base import EngineState


class StakeholdersMixin(EngineState):
    """Stakeholder satisfaction."""

    def _stakeholder_progress(self) -> float:
        """
        Delivered share of the work stakeholders track, weighted by effort.

        Stakeholders track the scenario's critical path (original_is_critical_path,
        so tasks the agent escalated don't join it) and judge it by the effort
        delivered: done tasks' original_effort over all in-scope critical
        tasks' original_effort. A scenario without critical-path tasks is
        judged on all in-scope tasks the same way. Cancelled alternatives are
        out of scope; deferred tasks count as undelivered.
        """
        scope = [t for t in self._project.tasks if t.in_scope]
        tracked = [t for t in scope if t.original_is_critical_path] or scope
        total = sum(t.original_effort for t in tracked)
        if total <= 0:
            return 1.0
        return sum(t.original_effort for t in tracked if t.status == "done") / total

    def _lower_satisfaction(self, amount: float, task_id: Optional[str] = None) -> None:
        """
        Lower stakeholder satisfaction by ``amount`` (not below 0).

        ``task_id`` names the task the loss is about (a scope cut), if any.
        """
        ps = self._project
        ps.stakeholder_satisfaction = max(0.0, ps.stakeholder_satisfaction - amount)

    def _update_stakeholder_satisfaction(self, day: Optional[int] = None) -> None:
        """
        Move stakeholder satisfaction with progress against the schedule.

        Expected progress is the share of the timeline used (day / total_days,
        for today unless ``day`` is given); actual progress is
        _stakeholder_progress(). On or ahead of schedule satisfaction rises by
        0.02 (up to 1.0); behind it, it falls by 0.1 x the gap.
        """
        ps = self._project
        if day is None:
            day = ps.day
        expected_progress = day / ps.total_days
        actual_progress = self._stakeholder_progress()

        # Adjust satisfaction based on progress differential
        if actual_progress >= expected_progress:
            ps.stakeholder_satisfaction = min(1.0, ps.stakeholder_satisfaction + 0.02)
        else:
            gap = expected_progress - actual_progress
            ps.stakeholder_satisfaction = max(0.0, ps.stakeholder_satisfaction - gap * 0.1)
