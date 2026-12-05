"""
Medium Task: Startup MVP Crunch (seed 1337).

The scenario is defined as data in tasks/scenarios/medium.yaml; this module only
loads it.
"""

from typing import Any, Dict

from .loader import load_scenario


def get_medium_task() -> Dict[str, Any]:
    """Load the medium scenario configuration: Startup MVP Crunch."""
    return load_scenario("medium")
