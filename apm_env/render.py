"""
Plain-text rendering of an observation (plan #119).

``render_text(observation)`` returns an ASCII-only, deterministic view for
debugging and for LLM prompts: the project header, a Gantt-style table of
tasks (status, progress bar, deadline, assignees), the team (assignment,
burnout bar, availability) and the recent events::

    Day 3/20 | budget 91,000 | done 25% | critical path 20% | burnout 0.12
    TASKS
    ...

The timeline column has one cell per project day (scaled down past
``TIMELINE_MAX`` days): ``^`` under the header marks today, ``D`` on a task's
row its deadline.

A task bar shows how much of the effort is done (``remaining_effort`` against
``original_effort``, as the observation reports them). A ``!`` after the due
day marks an overdue task. Names are cut to fit and non-ASCII characters
become ``?``.
"""

from __future__ import annotations

from typing import List

from .models import ProjectObservation, TaskState

BAR_WIDTH = 20
BURNOUT_WIDTH = 10
NAME_WIDTH = 24
MAX_EVENTS = 8
TIMELINE_MAX = 40


def _cell(day: int, total_days: int, cells: int) -> int:
    """The timeline cell of a (1-based) project day."""
    return min(cells - 1, max(0, (day - 1) * cells // max(1, total_days)))


def _ascii(text: str, width: int) -> str:
    clean = text.encode("ascii", "replace").decode("ascii").replace("\n", " ")
    return clean if len(clean) <= width else clean[: width - 3] + "..."


def _bar(fraction: float, width: int) -> str:
    fraction = min(1.0, max(0.0, fraction))
    filled = int(round(fraction * width))
    return "[" + "#" * filled + "." * (width - filled) + "]"


def _progress(task: TaskState) -> float:
    if task.status == "done":
        return 1.0
    if task.original_effort <= 0:
        return 0.0
    # Clamped: a scope change can push the remaining effort past the original
    return min(1.0, max(0.0, 1.0 - task.remaining_effort / task.original_effort))


def render_text(observation: ProjectObservation) -> str:
    """The observation as ASCII text (see the module docstring)."""
    obs = observation
    total_days = obs.day + obs.days_remaining
    lines: List[str] = [
        f"Day {obs.day}/{total_days} | budget {obs.budget_remaining:,.0f} | "
        f"done {obs.project_completion:.0%} | critical path {obs.critical_path_progress:.0%} | "
        f"burnout {obs.average_burnout:.2f}",
        "",
        "TASKS",
    ]
    cells = max(1, min(total_days, TIMELINE_MAX))
    axis = [" "] * cells
    axis[_cell(max(1, obs.day), total_days, cells)] = "^"
    prefix = f"{'id':<14}{'status':<13}{'pri':<9}{'progress':<30}{'due':<6}"
    lines.append(prefix + f"{'days':<{cells + 1}}team")
    lines.append((" " * len(prefix) + "".join(axis)).rstrip())
    names = {e.id: e.name or e.id for e in obs.employees}
    for t in obs.tasks:
        progress = _progress(t)
        due = ""
        timeline = ["."] * cells
        if t.deadline_day is not None:
            overdue = t.status not in ("done", "cancelled", "dropped") and obs.day > t.deadline_day
            due = f"d{t.deadline_day}" + ("!" if overdue else "")
            timeline[_cell(t.deadline_day, total_days, cells)] = "D"
        crit = "*" if t.is_critical_path else " "
        team = ",".join(_ascii(names.get(e, e), 10) for e in t.assigned_employees)
        lines.append(
            f"{_ascii(t.id, 13):<14}{t.status:<13}{t.priority:<9}"
            f"{crit}{_bar(progress, BAR_WIDTH)} {progress:>4.0%}  {due:<6}"
            f"{''.join(timeline)} {team}".rstrip()
        )
    lines.append("(* = critical path, ! = overdue)")

    lines += ["", "TEAM", f"{'name':<{NAME_WIDTH}}{'status':<24}{'burnout':<20}skills"]
    task_names = {t.id: t.id for t in obs.tasks}
    for e in obs.employees:
        if not e.available:
            back = f" until d{e.unavailable_until}" if e.unavailable_until is not None else ""
            status = "away" + back
        elif e.assigned_task_id is not None:
            status = "on " + task_names.get(e.assigned_task_id, e.assigned_task_id)
        else:
            status = "idle"
        lines.append(
            f"{_ascii(e.name or e.id, NAME_WIDTH - 1):<{NAME_WIDTH}}"
            f"{_ascii(status, 23):<24}"
            f"{_bar(e.burnout, BURNOUT_WIDTH)} {e.burnout:>4.0%}  "
            f"{_ascii(','.join(e.skills), 30)}".rstrip()
        )

    lines += ["", "EVENTS"]
    events = [m.strip() for m in obs.message.split(" | ") if m.strip()] if obs.message else []
    for message in events[-MAX_EVENTS:]:
        lines.append("- " + _ascii(message, 110))
    if not events:
        lines.append("- (none)")
    return "\n".join(lines) + "\n"


__all__ = ["render_text"]
