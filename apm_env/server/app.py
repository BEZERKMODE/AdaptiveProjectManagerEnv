"""
FastAPI application for the Adaptive Project Manager Environment.

This module creates an HTTP server that exposes the AdaptiveProjectManagerEnv
over HTTP and WebSocket endpoints, compatible with EnvClient.

Endpoints:
    - POST /reset: Reset the environment
    - POST /step: Execute an action
    - GET /state: Get current environment state
    - GET /schema: Get action/observation schemas
    - WS /ws: WebSocket endpoint for persistent sessions

Usage:
    # Development (with auto-reload):
    uvicorn apm_env.server.app:app --reload --host 0.0.0.0 --port 8000

    # Production:
    uvicorn apm_env.server.app:app --host 0.0.0.0 --port 8000 --workers 4

    # Or run directly:
    python -m apm_env.server.app

The top-level server/app.py is a thin shim around this module: OpenEnv's
`openenv validate` looks for a server/app.py with a main() function there.
"""

try:
    from openenv.core.env_server.http_server import create_app
except Exception as e:  # pragma: no cover
    raise ImportError(
        "openenv is required for the web interface. Install dependencies with '\n    uv sync\n'"
    ) from e

import os
from pathlib import Path
from typing import Mapping, Optional

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from ..models import ProjectAction, ProjectObservation
from ..names import ENV_NAME
from .custom_gradio_ui import build_gradio_ui
from .environment import AdaptiveProjectManagerEnv

# Ensure README is visible in OpenEnv web panel during local development.
# OpenEnv checks ENV_README_PATH; default lookup does not include repo-root README.md.
# This file is apm_env/server/app.py, so the repo root is three levels up (an
# installed wheel has no README there, and the check below skips it).
SERVER_DIR = Path(__file__).resolve().parent
repo_root = SERVER_DIR.parent.parent
readme_path = repo_root / "README.md"
os.environ.setdefault("ENABLE_WEB_INTERFACE", "true")
if readme_path.exists():
    os.environ.setdefault("ENV_README_PATH", str(readme_path))


# How many WebSocket sessions (each with its own environment instance) the
# server runs at once. Each AdaptiveProjectManagerEnv keeps all of its episode
# state on the instance (SUPPORTS_CONCURRENT_SESSIONS = True), so raising this
# is safe; the default of 1 keeps the single-session behaviour.
MAX_CONCURRENT_ENVS_VAR = "APM_MAX_CONCURRENT_ENVS"
DEFAULT_MAX_CONCURRENT_ENVS = 1


def max_concurrent_envs_from_env(environ: Optional[Mapping[str, str]] = None) -> int:
    """
    Read the concurrent-session limit from APM_MAX_CONCURRENT_ENVS.

    Unset or blank means DEFAULT_MAX_CONCURRENT_ENVS. Anything else must be a
    whole number of at least 1.

    Raises:
        ValueError: If the variable is set to anything else.
    """
    environ = os.environ if environ is None else environ
    raw = environ.get(MAX_CONCURRENT_ENVS_VAR, "").strip()
    if not raw:
        return DEFAULT_MAX_CONCURRENT_ENVS
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value < 1:
        raise ValueError(
            f"{MAX_CONCURRENT_ENVS_VAR} must be a whole number of at least 1, got {raw!r}"
        )
    return value


def build_app(max_concurrent_envs: Optional[int] = None) -> FastAPI:
    """
    Create the FastAPI app with the custom Mission Control Dashboard.

    max_concurrent_envs defaults to APM_MAX_CONCURRENT_ENVS (see
    max_concurrent_envs_from_env).
    """
    if max_concurrent_envs is None:
        max_concurrent_envs = max_concurrent_envs_from_env()
    application: FastAPI = create_app(
        AdaptiveProjectManagerEnv,
        ProjectAction,
        ProjectObservation,
        env_name=ENV_NAME,
        max_concurrent_envs=max_concurrent_envs,
        gradio_builder=build_gradio_ui,  # Use custom NASA-inspired dashboard
    )
    application.add_api_route("/dashboard", dashboard, methods=["GET"], response_class=HTMLResponse)
    return application


async def dashboard() -> HTMLResponse:
    """Serve static dashboard HTML if present."""
    dashboard_file = SERVER_DIR / "static" / "index.html"
    if dashboard_file.exists():
        return HTMLResponse(content=dashboard_file.read_text(encoding="utf-8"))
    return HTMLResponse(
        content="<h1>Dashboard not found</h1><p>Add apm_env/server/static/index.html and refresh.</p>",
        status_code=404,
    )


app = build_app()


def main(host: str = "0.0.0.0", port: int = 8000):
    """
    Entry point for direct execution via uv run or python -m.

    This function enables running the server without Docker:
        uv run --project . server
        uv run --project . server --port 8001
        python -m apm_env.server.app

    Args:
        host: Host address to bind to (default: "0.0.0.0")
        port: Port number to listen on (default: 8000)

    For production deployments, consider using uvicorn directly with
    multiple workers:
        uvicorn apm_env.server.app:app --workers 4
    """
    import uvicorn

    uvicorn.run(app, host=host, port=port)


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
