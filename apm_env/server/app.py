"""
FastAPI application for the Adaptive Project Manager Environment.

This module creates an HTTP server that exposes the AdaptiveProjectManagerEnv
over HTTP and WebSocket endpoints, compatible with EnvClient.

Endpoints:
    - POST /reset: Reset the environment
    - POST /step: Execute an action
    - GET /state: Get current environment state
    - GET /schema: Get action/observation schemas
    - GET /tasks: List the scenarios (see info.py)
    - GET /version: Package and scoring versions (see info.py)
    - GET /dashboard: Static dashboard page
    - WS /ws: WebSocket endpoint for persistent sessions

Usage:
    # Development (with auto-reload):
    uvicorn apm_env.server.app:app --reload --host 0.0.0.0 --port 8000

    # Production:
    uvicorn apm_env.server.app:app --host 0.0.0.0 --port 8000 --workers 4

    # Or run directly (see main() for --host / --port):
    uv run server --port 8001
    python -m apm_env.server.app --port 8001

The top-level server/app.py is a thin shim around this module: OpenEnv's
`openenv validate` looks for a server/app.py with a main() function there.
"""

try:
    from openenv.core.env_server.http_server import create_app
except Exception as e:  # pragma: no cover
    raise ImportError(
        "openenv is required for the web interface. Install dependencies with '\n    uv sync\n'"
    ) from e

import argparse
import os
from pathlib import Path
from typing import Mapping, Optional, Sequence

from fastapi import FastAPI, Request, status
from fastapi.responses import HTMLResponse, JSONResponse

from ..models import ProjectAction, ProjectObservation
from ..names import ENV_NAME
from ..tasks import UnknownTaskError
from .custom_gradio_ui import build_gradio_ui
from .environment import AdaptiveProjectManagerEnv, EpisodeNotStartedError
from .info import TasksResponse, VersionResponse, tasks, version_info
from .structured_log import RequestIdMiddleware, configure_logging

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


# The static dashboard page served at /dashboard. It is a single
# self-contained file, so build_app reads it once instead of on every request.
DASHBOARD_FILE = SERVER_DIR / "static" / "index.html"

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


def build_app(
    max_concurrent_envs: Optional[int] = None, dashboard_file: Path = DASHBOARD_FILE
) -> FastAPI:
    """
    Create the FastAPI app with the custom Mission Control Dashboard.

    max_concurrent_envs defaults to APM_MAX_CONCURRENT_ENVS (see
    max_concurrent_envs_from_env). dashboard_file is read once, here; /dashboard
    serves that copy (404 if the file was missing). Also sets up key=value
    logging at APM_LOG_LEVEL with a request id per HTTP request / WebSocket
    connection (see structured_log).
    """
    configure_logging()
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
    # reset(task_id=<unknown>) is the client's mistake: 422 with the valid ids,
    # not a 500 with a traceback (covers POST /reset and POST /web/reset; the
    # WebSocket already answers with an error message carrying the same text).
    application.add_exception_handler(UnknownTaskError, unknown_task_response)
    # POST /step without a session: OpenEnv's HTTP endpoints build a fresh
    # environment per request, so there is no episode to step. 409 pointing at
    # the WebSocket session API rather than a 500.
    application.add_exception_handler(EpisodeNotStartedError, episode_not_started_response)
    application.add_middleware(RequestIdMiddleware)
    application.add_api_route(
        "/tasks", tasks, methods=["GET"], response_model=TasksResponse, tags=["Environment Info"]
    )
    application.add_api_route(
        "/version",
        version_info,
        methods=["GET"],
        response_model=VersionResponse,
        tags=["Environment Info"],
    )
    application.add_api_route(
        "/dashboard",
        dashboard_route(dashboard_file),
        methods=["GET"],
        response_class=HTMLResponse,
    )
    return application


async def unknown_task_response(request: Request, exc: Exception) -> JSONResponse:
    """422 response for UnknownTaskError: the message, the task_id and the valid ids."""
    assert isinstance(exc, UnknownTaskError)
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        content={"detail": str(exc), "task_id": exc.task_id, "available": exc.available},
    )


# Why POST /step can't continue an episode started by POST /reset.
NO_EPISODE_HINT = (
    "No episode in progress. Over HTTP, POST /reset and POST /step each run on a "
    "fresh environment, so an episode cannot span requests. For multi-step "
    "episodes use the WebSocket session API at /ws (e.g. AdaptiveProjectManagerClient "
    "from apm_env.client), which keeps one environment per connection."
)


async def episode_not_started_response(request: Request, exc: Exception) -> JSONResponse:
    """409 response for EpisodeNotStartedError, pointing at the WebSocket API."""
    assert isinstance(exc, EpisodeNotStartedError)
    return JSONResponse(
        status_code=status.HTTP_409_CONFLICT,
        content={"detail": NO_EPISODE_HINT, "error": str(exc), "websocket": "/ws"},
    )


def dashboard_route(dashboard_file: Path):
    """Build the /dashboard handler, reading the page once (now) rather than per request."""
    page = dashboard_file.read_text(encoding="utf-8") if dashboard_file.is_file() else None

    async def dashboard() -> HTMLResponse:
        """Serve the static dashboard page."""
        if page is None:
            return HTMLResponse(
                content=(
                    "<h1>Dashboard not found</h1>"
                    f"<p>{dashboard_file.name} was missing when the server started.</p>"
                ),
                status_code=404,
            )
        return HTMLResponse(content=page)

    return dashboard


app = build_app()


DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8000


def _port(value: str) -> int:
    port = int(value)
    if not 0 < port < 65536:
        raise argparse.ArgumentTypeError(f"port must be between 1 and 65535, got {port}")
    return port


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse the server's command line (sys.argv[1:] when argv is None)."""
    parser = argparse.ArgumentParser(
        prog="server",
        description="Run the Adaptive Project Manager environment server (uvicorn).",
    )
    parser.add_argument(
        "--host", default=DEFAULT_HOST, help=f"address to bind (default: {DEFAULT_HOST})"
    )
    parser.add_argument(
        "--port", type=_port, default=DEFAULT_PORT, help=f"port (default: {DEFAULT_PORT})"
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """
    Run the server with uvicorn: the `server` console script and `python -m`.

        uv run server                      # 0.0.0.0:8000
        uv run server --port 8001
        uv run server --host 127.0.0.1 --port 8001
        python -m apm_env.server.app --port 8001

    argv defaults to the process's command line. For several worker processes
    run uvicorn directly: uvicorn apm_env.server.app:app --workers 4
    """
    args = parse_args(argv)

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
