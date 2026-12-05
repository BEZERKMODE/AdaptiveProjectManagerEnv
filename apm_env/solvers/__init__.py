"""
Planners that search the real environment for good action sequences (plan #113).

    >>> from apm_env.solvers import BeamSettings, solve
    >>> result = solve("easy", BeamSettings(beam_width=2, random_candidates=2))
    >>> result.completable, result.score >= result.heuristic_score
    (True, True)

The best score a planner finds is a lower bound on the scenario's optimum,
never the optimum itself (the search is not exhaustive).
"""

from .beam import BeamSettings, SolveResult, all_delivered, plan_action, replay, solve

__all__ = ["BeamSettings", "SolveResult", "all_delivered", "plan_action", "replay", "solve"]
