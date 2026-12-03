"""
Tuning constants of the simulation, as one validated model.

SimConfig holds every number that tunes the simulation's mechanics (burnout,
productivity, rewards, technical debt, ...). Its defaults are the values the
shipped benchmark uses; AdaptiveProjectManagerEnv exposes each field as an
upper-case class constant (``burnout_work_rate`` -> ``BURNOUT_WORK_RATE``),
which the simulation engine reads.

A scenario can override any field with an optional ``sim_config`` mapping,
e.g. ``"sim_config": {"burnout_work_rate": 0.2}``; the override applies to
that scenario's episodes only. validate_scenario checks it against this model
(unknown fields, wrong types and out-of-range values are errors).

This lives in tasks/ rather than server/ because it is part of the scenario
schema: tasks/validation.py checks it, and tasks/ must not import server/
(server imports tasks).
"""

from typing import Any, Dict, List, Mapping, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SimConfig(BaseModel):
    """The simulation's tuning constants. Defaults are the benchmark's values."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    # Burnout mechanics
    burnout_work_rate: float = Field(0.15, ge=0, description="Burnout increase per day of work")
    burnout_recovery_rate: float = Field(0.05, ge=0, description="Burnout decrease per day of rest")
    burnout_overtime_rate: float = Field(
        0.10, ge=0, description="Additional burnout per day of overtime"
    )
    burnout_productivity_threshold: float = Field(
        0.8, ge=0, le=1, description="Burnout above which productivity is penalized"
    )
    burnout_productivity_penalty: float = Field(
        0.5, ge=0, le=1, description="Productivity multiplier when burned out"
    )
    burnout_collapse_threshold: float = Field(
        0.9, ge=0, le=1, description="Burnout level considered collapsed"
    )
    rest_recovery_rate: float = Field(
        0.15,
        ge=0,
        description="Burnout decrease on a day off given with ProjectAction.rest",
    )

    # Productivity mechanics
    coordination_overhead: float = Field(
        0.15, ge=0, description="Coordination penalty per extra employee on a task"
    )
    overtime_productivity_boost: float = Field(
        1.2, gt=0, description="Productivity multiplier on overtime days"
    )
    overtime_productivity_cap: float = Field(
        1.5, gt=0, description="Maximum productivity modifier with overtime"
    )
    contractor_productivity: float = Field(
        0.8, gt=0, description="Contractor productivity relative to full-time staff"
    )
    ramp_up_penalty: float = Field(
        0.5, ge=0, le=1, description="Productivity multiplier on an employee's first day on a task"
    )
    effort_uncertainty_min: float = Field(
        0.8, gt=0, description="Minimum effort multiplier revealed when a task starts"
    )
    effort_uncertainty_max: float = Field(
        1.4, gt=0, description="Maximum effort multiplier revealed when a task starts"
    )

    # Reward shaping (penalties are magnitudes; they are subtracted)
    reward_critical_task: float = Field(5.0, ge=0, description="Completing a critical task")
    reward_normal_task: float = Field(2.0, ge=0, description="Completing any other task")
    reward_unblock: float = Field(1.0, ge=0, description="Per task unblocked")
    reward_critical_path_bonus: float = Field(
        1.5, ge=0, description="Per downstream task unblocked by completing a blocker"
    )
    reward_skill_match: float = Field(
        0.5, ge=0, description="Per accepted exact-skill assignment to a new task"
    )
    penalty_time_cost: float = Field(0.25, ge=0, description="Per day")
    penalty_overdue_critical: float = Field(
        3.0, ge=0, description="Per overdue critical task per day"
    )
    penalty_burnout_threshold: float = Field(
        0.6, ge=0, le=1, description="Burnout above which the burnout penalty applies"
    )
    penalty_burnout_multiplier: float = Field(
        2.0, ge=0, description="Burnout penalty per unit of burnout above the threshold"
    )
    penalty_reassignment: float = Field(
        0.5, ge=0, description="Per accepted reassignment off an unfinished task"
    )
    # reward = clip(raw / reward_normalize_factor, -1, 1); see docs/Reward_Design.md
    # and the note on REWARD_NORMALIZE_FACTOR in server/environment.py.
    reward_normalize_factor: float = Field(
        40.0, gt=0, description="Divisor that scales the raw step reward"
    )
    # Terminal reward: the final step also pays reward_terminal_score x the
    # final score (raw units), scaled by reward_normalize_factor but not
    # clipped, so the episode return follows the grader (docs/Reward_Design.md).
    reward_terminal_score: float = Field(
        800.0, ge=0, description="Raw reward per unit of final score, paid on the final step"
    )

    # Technical debt mechanics (scenarios with technical_debt on)
    technical_debt: bool = Field(
        False,
        description=(
            "A task finished by one person with a poor skill match (worse on overtime) "
            "spawns a bug-fix task a few days later; on in the medium- and hard-tier "
            "scenarios"
        ),
    )
    tech_debt_quality_threshold: float = Field(
        0.5, ge=0, description="Skill-match quality below which a finished task spawns a bug"
    )
    tech_debt_overtime_penalty: float = Field(
        0.7, ge=0, le=1, description="Quality multiplier on overtime days"
    )
    tech_debt_bug_effort_ratio: float = Field(
        0.4, gt=0, description="Bug effort as a fraction of the original task's effort"
    )
    tech_debt_min_delay: int = Field(2, ge=1, description="Minimum days before a bug appears")
    tech_debt_max_delay: int = Field(4, ge=1, description="Maximum days before a bug appears")

    # Emergency funding (once per episode)
    emergency_funding_amount: float = Field(
        20000.0, ge=0, description="Budget added by emergency funding"
    )
    emergency_funding_satisfaction_cost: float = Field(
        0.15, ge=0, le=1, description="Stakeholder satisfaction lost by emergency funding"
    )

    # Escalation
    max_reprioritizations: int = Field(
        3, ge=0, description="Tasks the agent may escalate to critical per episode"
    )

    # Scheduled-event effects
    burnout_check_default_duration: int = Field(
        4, ge=1, description="Days a burnout_check penalty lasts if the event omits it"
    )

    # Optional mechanics (Phase 6). Each is off by default, so the shipped
    # scenarios behave exactly as before; a scenario turns one on in its
    # sim_config.
    stochastic_risks: bool = Field(
        False,
        description=(
            "Each risk happens on its trigger_day with its probability (drawn from the "
            "'risks' random stream); the scheduled events linked to a risk that doesn't "
            "happen are skipped"
        ),
    )
    risk_mitigation: bool = Field(
        False,
        description=(
            "The agent may mitigate a risk before its trigger_day (ProjectAction."
            "mitigate_risks), paying risk_mitigation_cost, to scale down its linked events"
        ),
    )
    risk_mitigation_cost: float = Field(
        5000.0, ge=0, description="Budget spent to mitigate one risk (risk_mitigation)"
    )
    risk_mitigation_impact: float = Field(
        0.5,
        ge=0,
        le=1,
        description=(
            "Share of a mitigated risk's impact that remains (risk_mitigation); "
            "0 prevents its events entirely"
        ),
    )
    skill_practice: bool = Field(
        False,
        description=(
            "Each day of work on a task raises the worker's proficiency level in its "
            "required skill (EmployeeState.skill_levels) by skill_practice_rate"
        ),
    )
    skill_practice_rate: float = Field(
        0.02, ge=0, description="Proficiency gained per day of work (skill_practice)"
    )
    skill_practice_cap: float = Field(
        1.0, ge=0, le=1, description="Level practice can raise a skill to (skill_practice)"
    )
    contractor_lead_time: int = Field(
        0,
        ge=0,
        description=(
            "Days from hiring a contractor to their first working day "
            "(0: they work the day they are hired)"
        ),
    )
    contractor_release: bool = Field(
        False,
        description="The agent may let the contractor go (ProjectAction.release_contractor)",
    )
    communication_overhead: float = Field(
        0.0,
        ge=0,
        description=(
            "Team-wide communication cost: each day, all work is multiplied by "
            "1 / (1 + communication_overhead x n(n-1)/2), n = people working that day "
            "(0: off)"
        ),
    )

    scope_negotiation: bool = Field(
        False,
        description=(
            "The agent may negotiate unfinished tasks out of the scope (ProjectAction."
            "cut_scope) at a stakeholder satisfaction cost; cut tasks count as undelivered"
        ),
    )
    scope_cut_satisfaction_cost: float = Field(
        0.1,
        ge=0,
        le=1,
        description=(
            "Stakeholder satisfaction lost by cutting a critical-priority task that has no work "
            "done (scope_negotiation); scaled by priority (high 0.75, medium 0.5, low 0.25) and "
            "by the share of the task still undelivered"
        ),
    )

    quality_tracking: bool = Field(
        False,
        description=(
            "Track the quality of each task's work and draw escaped bugs from low-quality "
            "work at release (the episode's end); the final score then includes a quality "
            "component (graders/base_grader.py)"
        ),
    )
    quality_overtime_factor: float = Field(
        0.8, ge=0, le=1, description="Work quality multiplier on overtime days (quality_tracking)"
    )
    quality_burnout_factor: float = Field(
        0.7,
        ge=0,
        le=1,
        description=(
            "Work quality multiplier for an employee above burnout_productivity_threshold "
            "(quality_tracking)"
        ),
    )
    quality_pair_bonus: float = Field(
        0.5,
        ge=0,
        le=1,
        description=(
            "Share of the missing quality recovered when 2+ people work on a task "
            "(review; quality_tracking)"
        ),
    )
    quality_bug_rate: float = Field(
        1.0,
        ge=0,
        le=1,
        description=(
            "Chance that a done task escapes a bug at release, per unit of missing quality "
            "(quality_tracking)"
        ),
    )

    partial_observability: bool = Field(
        False,
        description=(
            "Observations show each task's effort as a noisy estimate (a fixed, seeded "
            "factor per task, see observation_noise) and hide risks until they happen; "
            "the simulation and the grader still use the true values"
        ),
    )
    observation_noise: float = Field(
        0.25,
        ge=0,
        lt=1,
        description=(
            "Under partial_observability, each task's observed effort is its true effort x a "
            "factor drawn once per task from [1 - observation_noise, 1 + observation_noise]"
        ),
    )

    weekends: bool = Field(
        False,
        description=(
            "A 7-day calendar: the weekend_days of each week are not worked (no progress, "
            "the team recovers, reduced running costs) but still count toward total_days"
        ),
    )
    weekend_days: List[int] = Field(
        default_factory=lambda: [6, 7],
        description=(
            "Days of the week (1-7; project day 1 is day 1 of the first week) that are not "
            "worked (weekends)"
        ),
    )
    weekend_cost_share: float = Field(
        0.0,
        ge=0,
        le=1,
        description="Share of a working day's running costs charged on a weekend day (weekends)",
    )

    @model_validator(mode="after")
    def _check_ranges(self) -> "SimConfig":
        if self.effort_uncertainty_min > self.effort_uncertainty_max:
            raise ValueError("effort_uncertainty_min must not exceed effort_uncertainty_max")
        if self.tech_debt_min_delay > self.tech_debt_max_delay:
            raise ValueError("tech_debt_min_delay must not exceed tech_debt_max_delay")
        if any(not 1 <= d <= 7 for d in self.weekend_days):
            raise ValueError("weekend_days must be days of the week from 1 to 7")
        if len(set(self.weekend_days)) != len(self.weekend_days):
            raise ValueError("weekend_days must not repeat a day")
        if len(self.weekend_days) >= 7:
            raise ValueError("weekend_days must leave at least one working day a week")
        return self

    @staticmethod
    def constant_name(field: str) -> str:
        """The environment class constant for a field (``x_y`` -> ``X_Y``)."""
        return field.upper()

    @classmethod
    def overrides(cls, sim_config: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
        """
        Validate a scenario's ``sim_config`` and return only the fields it sets.

        Raises:
            pydantic.ValidationError (a ValueError): if it is invalid.
        """
        if sim_config is None:
            return {}
        return cls.model_validate(sim_config).model_dump(exclude_unset=True)
