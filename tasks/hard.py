"""
Hard Task: Enterprise Migration Crisis (seed 9001).

The scenario is defined as data in tasks/scenarios/hard.yaml; this module only
loads it.
"""

from typing import Any, Dict

from .loader import load_scenario


def get_hard_task() -> Dict[str, Any]:
    """Load the hard scenario configuration: Enterprise Migration Crisis."""
    return load_scenario("hard")
