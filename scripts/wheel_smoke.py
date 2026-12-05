"""
Smoke-test an installed apm_env wheel.

Meant to run with the interpreter of a clean virtual environment that has only
the built wheel (and its dependencies) installed, from outside the checkout,
so nothing is imported from the source tree:

    uv build
    uv venv /tmp/apm-wheel --python 3.12
    uv pip install --python /tmp/apm-wheel/bin/python dist/*.whl
    cd /tmp && /tmp/apm-wheel/bin/python -I /path/to/repo/scripts/wheel_smoke.py

It checks that the package imports from site-packages (not the checkout),
that every shipped scenario file is packaged and plays through reset and step
to the end of an episode, and that the server app imports and serves
/health and that /dashboard redirects to the Gradio UI.

CI runs it in .github/workflows/package.yml. Exits non-zero on any failure.
"""

import sys
from pathlib import Path

CHECKOUT = Path(__file__).resolve().parent.parent
SCENARIOS = ("easy", "medium", "hard")
MAX_STEPS = 100


def check(condition: bool, message: str) -> None:
    if not condition:
        print(f"[FAIL] {message}")
        sys.exit(1)
    print(f"[OK] {message}")


def main() -> None:
    import apm_env
    from apm_env import AdaptiveProjectManagerEnv, Assignment, ProjectAction

    package_dir = Path(apm_env.__file__).resolve().parent
    check(
        CHECKOUT not in package_dir.parents,
        f"apm_env is imported from the installed wheel ({package_dir})",
    )

    for task_id in SCENARIOS:
        env = AdaptiveProjectManagerEnv()
        obs = env.reset(task_id=task_id)
        check(not obs.done and obs.tasks and obs.employees, f"{task_id}: reset")

        steps = 0
        while not obs.done and steps < MAX_STEPS:
            # Put every available employee on the first open task needing
            # their skill; enough to make progress and reach the end.
            assignments = []
            for employee in obs.employees:
                if not employee.available:
                    continue
                for task in obs.tasks:
                    if (
                        task.status in ("todo", "in_progress")
                        and task.required_skill in employee.skills
                    ):
                        assignments.append(Assignment(employee_id=employee.id, task_id=task.id))
                        break
            obs = env.step(ProjectAction(assignments=assignments))
            steps += 1
        score = obs.final_score
        check(
            obs.done and score is not None and 0.0 <= score <= 1.0,
            f"{task_id}: episode ends after {steps} steps with score {score}",
        )

    from fastapi.testclient import TestClient

    from apm_env.server.app import app

    client = TestClient(app)
    check(client.get("/health").status_code == 200, "server app: GET /health")
    dashboard = client.get("/dashboard", follow_redirects=False)
    check(
        dashboard.status_code == 307 and dashboard.headers["location"] == "/web/",
        "server app: GET /dashboard redirects to the Gradio UI",
    )
    print("[SUCCESS] wheel smoke test passed")


if __name__ == "__main__":
    main()
