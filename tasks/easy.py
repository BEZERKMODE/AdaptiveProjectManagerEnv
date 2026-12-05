"""
Easy Task: Small Web Launch (seed 42).

The scenario is defined as data in tasks/scenarios/easy.yaml; this module only
loads it.
"""

from typing import Any, Dict

from .loader import load_scenario


def get_easy_task() -> Dict[str, Any]:
    """Load the easy scenario configuration: Small Web Launch."""
    return load_scenario("easy")
