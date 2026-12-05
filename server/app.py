"""
Thin entry point for OpenEnv tooling; the application lives in apm_env.server.app.

`openenv validate` checks for a server/app.py at the environment root that
defines main() and calls it under ``if __name__ == "__main__"``, so this shim
re-exports the app and main() from the package. It also keeps
``uvicorn server.app:app`` working from a checkout. Deployments (Dockerfile,
openenv.yaml, the ``server`` console script) use apm_env.server.app directly.

Usage (from the repository root):
    python -m server.app [--port 8001]
"""

from apm_env.server.app import app

__all__ = ["app", "main"]


def main(host: str = "0.0.0.0", port: int = 8000) -> None:
    """Run the server (delegates to apm_env.server.app.main)."""
    from apm_env.server.app import main as package_main

    package_main(host=host, port=port)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    # Call main() with parsed arguments
    if args.port != 8000:
        main(port=args.port)
    else:
        main()  # `openenv validate` expects a literal main() call here
