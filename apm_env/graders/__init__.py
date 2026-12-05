"""Grader modules for the Adaptive Project Manager Environment."""

from .base_grader import compute_final_score
from .easy_grader import grade_easy
from .hard_grader import grade_hard
from .medium_grader import grade_medium
from .version import SCORING_VERSION

GRADER_REGISTRY = {
    "easy": grade_easy,
    "small_web_launch": grade_easy,
    "medium": grade_medium,
    "startup_mvp_crunch": grade_medium,
    "hard": grade_hard,
    "enterprise_migration_crisis": grade_hard,
    # Hand-authored scenarios without scenario-specific rules (plan #108-#111)
    "mobile_app_launch": compute_final_score,
    "mobile": compute_final_score,
    "data_platform_migration": compute_final_score,
    "data_migration": compute_final_score,
    "security_incident_response": compute_final_score,
    "incident_response": compute_final_score,
    "open_source_release": compute_final_score,
    "oss_release": compute_final_score,
    # Generated scenarios (tasks/generator.py) have no scenario-specific
    # rules: the base grader scores them.
    "generated_easy": compute_final_score,
    "generated_medium": compute_final_score,
    "generated": compute_final_score,
    "generated_hard": compute_final_score,
    "generated_expert": compute_final_score,
}

__all__ = [
    "GRADER_REGISTRY",
    "SCORING_VERSION",
    "compute_final_score",
    "grade_easy",
    "grade_medium",
    "grade_hard",
]
