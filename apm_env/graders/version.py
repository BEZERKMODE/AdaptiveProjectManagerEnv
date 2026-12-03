"""
Version of the scoring rules (step reward and final grader).

Bump SCORING_VERSION in any change that alters step rewards or final scores,
so benchmark results produced under different rules aren't compared by
mistake. The scoring before versioning was introduced is implicitly "1".

Version history:
    "2": the first versioned release. Covers every score-changing fix made
         before it was published:
         - simulator-correctness fixes (overtime, burnout, budget, timeline,
           task status and deadline handling)
         - the skill-match bonus counts each accepted assignment once
           (duplicates and rejected assignments earn nothing)
         - the reassignment penalty counts each accepted reassignment once
           (rejected and repeated assignments aren't penalized)
         - escalating tasks to critical is limited to 3 tasks per episode
         - completion rewards and the grader use each task's original
           (scenario-defined) priority and critical flag
         - emergency funding can be granted once per episode
         - the budget score is measured against the original budget, so
           emergency funding never raises it
         - an employee made unavailable by an event comes back with no
           workload, so they recover from burnout when left idle
         - the step reward is clip(raw / 40, -1, 1) instead of
           clip(raw / 10, -1, 1), so large completions no longer saturate;
           the unscaled raw_reward is reported alongside it
         - stakeholder satisfaction tracks the effort-weighted delivery of
           the scenario's original critical path (all tasks if it has
           none), not the count of done critical tasks
         - the skill-match bonus only counts accepted assignments that change
           an employee's task (or give an idle employee work); restating a
           standing assignment earns nothing (final scores unchanged)
         - partial skill credit (0.5 productivity, and enough quality to
           avoid technical debt) comes from an explicit related-skills table
           (tasks/skills.py) instead of a substring check, which never fired
           for the shipped skills; e.g. frontend now half-covers ui_design
           and backend half-covers api
         - each random mechanic (effort uncertainty, technical-debt bug
           delay) draws from its own stream derived from the scenario seed,
           instead of all sharing one random.Random(seed); every scenario's
           random draws changed once
         - an episode ended early by a failure (budget exhausted, burnout
           collapse, deadlock, stall) has its remaining days settled before
           grading: the current team's running costs are charged and
           stakeholder satisfaction is updated for each day with no progress
           (burnout unchanged), and the settled days count as used for the
           early-finish bonus, so failing early can't lock in a better score
           (found by the exploit suite: permanent overtime on hard collapsed
           the team sooner and outscored the heuristic)
         - the final step's reward also pays a terminal reward of
           800 x final score in raw units (reward_breakdown
           "terminal_score"), i.e. 20 x final score after scaling, scaled
           but not clipped, so the episode return follows the final score
           (final scores unchanged)
         - technical debt is a scenario setting (SimConfig.technical_debt,
           on in medium, hard, mobile_app_launch, data_platform_migration,
           security_incident_response and the generated medium/hard
           presets) instead of a check for the task ids "medium" and
           "hard", so the aliases startup_mvp_crunch and
           enterprise_migration_crisis score exactly like their canonical
           ids; medium and hard are unchanged, and so are the published
           baselines (heuristic, idle, random) on every scenario

Scoring rules of optional mechanics (Phase 6). They only apply in scenarios
that turn the mechanic on, which no shipped scenario does, so they don't
change any shipped score and the version stays "2":
    - scope_negotiation: a task cut with ProjectAction.cut_scope ("dropped")
      counts as undelivered, and a project with dropped tasks earns no
      early-finish bonus (base_grader._compute_deadline_score)
    - quality_tracking: the final score is (1 - 0.1) x the usual score +
      0.1 x the quality score (share of the delivered effort that shipped
      without an escaped bug), before the scenario's own adjustments
      (base_grader.QUALITY_WEIGHT)
"""

SCORING_VERSION = "2"
