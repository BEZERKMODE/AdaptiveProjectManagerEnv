"""Backward-compatibility shim: the client lives in ``apm_env.client``.

Kept so ``from client import AdaptiveProjectManagerClient`` keeps working when
running from a checkout of this repository. New code should import from
``apm_env`` (or ``apm_env.client``).
"""

from apm_env.client import AdaptiveProjectManagerClient

__all__ = ["AdaptiveProjectManagerClient"]
