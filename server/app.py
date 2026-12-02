"""
Thin entry point for OpenEnv tooling; the application lives in apm_env.server.app.

`openenv validate` checks for a server/app.py at the environment root that
defines main() and calls it under ``if __name__ == "__main__"``, so this shim
re-exports the app and wraps main() from the package. It also keeps
``uvicorn server.app:app`` working from a checkout. Deployments (Dockerfile,
openenv.yaml, the ``server`` console script) use apm_env.server.app directly.

Usage (from the repository root):
    python -m server.app [--host HOST] [--port PORT]
"""

from typing import Optional, Sequence

from apm_env.server.app import app

__all__ = ["app", "main"]


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Run the server (delegates to apm_env.server.app.main; same --host / --port)."""
    from apm_env.server.app import main as package_main

    package_main(argv)


if __name__ == "__main__":
    main()
