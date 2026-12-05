"""
Policies: rule-based agents for baselines, tests and evaluation.

Every policy implements Policy: reset(seed) at the start of an episode, then
act(observation) -> ProjectAction once per step.

    >>> from apm_env.policies import make_policy
    >>> policy = make_policy("heuristic")
"""

from typing import Callable, Dict

from .base import CONTINGENCIES, Contingency, Policy
from .heuristic import HeuristicPolicy, heuristic_action
from .idle import IdlePolicy
from .random_policy import RandomPolicy
from .rollout import EpisodeOutcome, run_episode

#: Policies by name, each built with no arguments (RandomPolicy seeded with 0).
POLICY_REGISTRY: Dict[str, Callable[[], Policy]] = {
    HeuristicPolicy.name: HeuristicPolicy,
    RandomPolicy.name: RandomPolicy,
    IdlePolicy.name: IdlePolicy,
}


def make_policy(name: str) -> Policy:
    """Build the registered policy called ``name``."""
    try:
        factory = POLICY_REGISTRY[name]
    except KeyError:
        known = ", ".join(sorted(POLICY_REGISTRY))
        raise ValueError(f"unknown policy {name!r} (known: {known})") from None
    return factory()


__all__ = [
    "CONTINGENCIES",
    "Contingency",
    "EpisodeOutcome",
    "HeuristicPolicy",
    "IdlePolicy",
    "POLICY_REGISTRY",
    "Policy",
    "RandomPolicy",
    "heuristic_action",
    "make_policy",
    "run_episode",
]
