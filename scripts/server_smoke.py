"""
Smoke-test a running environment server, e.g. the Docker image.

    docker build -t adaptive-project-manager:latest .
    docker run -d -p 8000:8000 adaptive-project-manager:latest
    uv run python scripts/server_smoke.py http://localhost:8000

Waits for /health, then checks GET /tasks, /version and /dashboard, that
POST /reset works and that POST /step without a session is the documented 409,
and plays one easy episode to the end over the WebSocket session API with
AdaptiveProjectManagerClient. Works against any server: `uv run server` too.

CI runs it against the image in .github/workflows/docker.yml. Exits non-zero
on any failure.
"""

import argparse
import asyncio
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from apm_env.client import AdaptiveProjectManagerClient  # noqa: E402
from apm_env.graders.version import SCORING_VERSION  # noqa: E402
from apm_env.models import Assignment, ProjectAction, ProjectObservation  # noqa: E402

MAX_STEPS = 100


def check(condition: bool, message: str) -> None:
    if not condition:
        print(f"[FAIL] {message}")
        sys.exit(1)
    print(f"[OK] {message}")


def request(
    base_url: str, method: str, path: str, body: Optional[Dict[str, Any]] = None
) -> Tuple[int, str]:
    """(status, body text) of one HTTP request; HTTP errors are returned, not raised."""
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        base_url + path, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            return response.status, response.read().decode()
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode()


def wait_for_health(base_url: str, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while True:
        try:
            status, _ = request(base_url, "GET", "/health")
            if status == 200:
                break
        except OSError:
            pass
        if time.monotonic() > deadline:
            check(False, f"GET /health answers 200 within {timeout:.0f}s")
        time.sleep(1)
    check(True, "GET /health")


def check_http(base_url: str, expect_version: Optional[str]) -> None:
    status, body = request(base_url, "GET", "/tasks")
    task_ids = [t["task_id"] for t in json.loads(body)["tasks"]] if status == 200 else []
    check({"easy", "medium", "hard"} <= set(task_ids), f"GET /tasks lists {task_ids}")

    status, body = request(base_url, "GET", "/version")
    info = json.loads(body) if status == 200 else {}
    check(
        info.get("scoring_version") == SCORING_VERSION and bool(info.get("version")),
        f"GET /version: {info}",
    )
    if expect_version is not None:
        check(info.get("version") == expect_version, f"package version is {expect_version}")

    status, body = request(base_url, "GET", "/dashboard")
    check(
        status == 200 and "<html" in body.lower(),
        "GET /dashboard redirects to the Gradio UI (served, 200)",
    )

    status, body = request(base_url, "POST", "/reset", {"task_id": "easy"})
    obs = json.loads(body).get("observation", {}) if status == 200 else {}
    check(obs.get("days_remaining", 0) > 0, "POST /reset (easy)")

    action = {"assignments": [], "contingency_action": "none"}
    status, body = request(base_url, "POST", "/step", {"action": action})
    check(
        status == 409 and "/ws" in json.loads(body).get("detail", ""),
        "POST /step without a session is a 409 pointing at /ws",
    )


def heuristic_action(obs: ProjectObservation) -> ProjectAction:
    """Each available employee on the first open task needing their skill."""
    assignments = []
    for employee in obs.employees:
        if not employee.available:
            continue
        for task in obs.tasks:
            if task.status in ("todo", "in_progress") and task.required_skill in employee.skills:
                assignments.append(Assignment(employee_id=employee.id, task_id=task.id))
                break
    return ProjectAction(assignments=assignments)


async def check_websocket_episode(base_url: str) -> None:
    async with AdaptiveProjectManagerClient(base_url=base_url) as client:
        result = await client.reset(task_id="easy")
        check(not result.done and bool(result.observation.tasks), "WebSocket reset (easy)")
        steps = 0
        while not result.done and steps < MAX_STEPS:
            result = await client.step(heuristic_action(result.observation))
            steps += 1
    score = result.observation.final_score
    check(
        result.done and score is not None and 0.0 <= score <= 1.0,
        f"WebSocket episode ends after {steps} steps with score {score}",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("base_url", nargs="?", default="http://localhost:8000")
    parser.add_argument(
        "--wait", type=float, default=120.0, help="seconds to wait for /health (default: 120)"
    )
    parser.add_argument(
        "--expect-version", help="fail unless GET /version reports this package version"
    )
    args = parser.parse_args()
    base_url = args.base_url.rstrip("/")

    wait_for_health(base_url, args.wait)
    check_http(base_url, args.expect_version)
    asyncio.run(check_websocket_episode(base_url))
    print("[SUCCESS] server smoke test passed")


if __name__ == "__main__":
    main()
