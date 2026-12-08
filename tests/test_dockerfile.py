"""Static checks on the Dockerfile and .dockerignore; they don't need Docker (plan #67-#71).

CI builds and runs the image itself (.github/workflows/docker.yml).
"""

import json
import re
import subprocess
import sys
import threading
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCKERFILE = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
DOCKERIGNORE = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8")


def _instructions(dockerfile: str = DOCKERFILE):
    """(INSTRUCTION, arguments) pairs, comments dropped and continuations joined."""
    joined = re.sub(r"\\\n", " ", dockerfile)
    result = []
    for line in joined.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        keyword, _, rest = line.partition(" ")
        result.append((keyword.upper(), rest.strip()))
    return result


def _final_stage():
    """The instructions of the last (runtime) stage."""
    instructions = _instructions()
    start = max(i for i, (keyword, _) in enumerate(instructions) if keyword == "FROM")
    return instructions[start:]


def _args():
    return dict(
        rest.split("=", 1) for keyword, rest in _instructions() if keyword == "ARG" and "=" in rest
    )


def test_base_image_is_pinned():
    base = _args()["BASE_IMAGE"]
    ref, _, digest = base.partition("@")
    image, _, tag = ref.rpartition(":")
    assert image == "ghcr.io/meta-pytorch/openenv-base"
    assert tag.startswith("sha-")  # openenv-base has no version tags; never `latest`
    assert re.fullmatch(r"sha256:[0-9a-f]{64}", digest)  # pinned by immutable digest


def test_every_stage_uses_the_base_image_arg():
    froms = [rest.split()[0] for keyword, rest in _instructions() if keyword == "FROM"]
    assert froms and all(f == "${BASE_IMAGE}" for f in froms)


def test_uv_comes_from_the_pinned_uv_image():
    copies = [rest for keyword, rest in _instructions() if keyword == "COPY"]
    uv_copies = [c for c in copies if "ghcr.io/astral-sh/uv:" in c]
    assert len(uv_copies) == 1
    version = re.search(r"--from=ghcr\.io/astral-sh/uv:(\S+) ", uv_copies[0]).group(1)
    assert re.fullmatch(r"\d+\.\d+\.\d+", version)  # a release, not `latest`
    assert "astral.sh/uv/install.sh" not in DOCKERFILE
    assert not re.search(r"curl[^\n]*\|\s*(ba)?sh", DOCKERFILE)


def test_runtime_runs_as_uid_1000():
    final = _final_stage()
    users = [rest for keyword, rest in final if keyword == "USER"]
    assert users, "the runtime stage must switch to a non-root user"
    uid = users[-1].replace("${APP_UID}", _args()["APP_UID"])
    assert uid == "1000"  # Hugging Face Spaces runs containers as uid 1000
    assert any(k == "RUN" and "useradd" in r and "--uid ${APP_UID}" in r for k, r in final)
    # Everything the app reads is owned by that user.
    copies = [rest for keyword, rest in final if keyword == "COPY"]
    assert copies and all("--chown=${APP_UID}:${APP_UID}" in c for c in copies)
    # The USER switch comes before the command it applies to.
    keywords = [keyword for keyword, _ in final]
    assert keywords.index("USER") < keywords.index("CMD")


def test_runtime_serves_port_8000():
    final = _final_stage()
    assert ("EXPOSE", "8000") in final
    cmd = [rest for keyword, rest in final if keyword == "CMD"][-1]
    assert "--port 8000" in cmd and "--host 0.0.0.0" in cmd


def _healthcheck_command():
    checks = [rest for keyword, rest in _final_stage() if keyword == "HEALTHCHECK"]
    assert len(checks) == 1
    _, _, command = checks[0].partition("CMD ")
    return json.loads(command)  # exec form: no shell needed


def test_healthcheck_uses_python_not_curl():
    command = _healthcheck_command()
    assert command[0] == "python"
    assert "curl" not in " ".join(command)
    assert "http://127.0.0.1:8000/health" in command[-1]


class _Health(BaseHTTPRequestHandler):
    status = 200

    def do_GET(self):  # noqa: N802 (http.server's naming)
        self.send_response(self.status if self.path == "/health" else 404)
        self.end_headers()

    def log_message(self, *args):
        pass


def _run_healthcheck(status):
    """Run the HEALTHCHECK command against a stub server answering /health with status."""
    handler = type("Handler", (_Health,), {"status": status})
    server = HTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        command = _healthcheck_command()
        script = command[-1].replace(":8000/", f":{server.server_port}/")
        return subprocess.run(
            [sys.executable, *command[1:-1], script], capture_output=True, timeout=10
        ).returncode
    finally:
        server.shutdown()
        server.server_close()


def test_healthcheck_passes_on_200_and_fails_otherwise():
    assert _run_healthcheck(200) == 0
    assert _run_healthcheck(503) != 0


# .dockerignore -----------------------------------------------------------------


def _docker_pattern(pattern: str) -> "re.Pattern[str]":
    """Docker's .dockerignore matching: from the context root; * stays within a
    directory, ** crosses directories."""
    pattern = pattern.strip().strip("/")
    regex = ""
    i = 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            regex, i = regex + "(?:.*/)?", i + 3
        elif pattern.startswith("**", i):
            regex, i = regex + ".*", i + 2
        elif pattern[i] == "*":
            regex, i = regex + "[^/]*", i + 1
        elif pattern[i] == "?":
            regex, i = regex + "[^/]", i + 1
        elif pattern[i] == "[":
            close = pattern.index("]", i)
            regex, i = regex + pattern[i : close + 1], close + 1
        else:
            regex, i = regex + re.escape(pattern[i]), i + 1
    return re.compile(regex + r"\Z")


@lru_cache(maxsize=None)
def _dockerignore_rules():
    rules = []
    for line in DOCKERIGNORE.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        negated = line.startswith("!")
        rules.append((negated, _docker_pattern(line.lstrip("!"))))
    return rules


def _docker_ignores(path: str) -> bool:
    """Whether .dockerignore leaves path out of the build context. A pattern
    matching a parent directory matches the path; the last matching rule wins."""
    parts = path.split("/")
    prefixes = ["/".join(parts[: i + 1]) for i in range(len(parts))]
    ignored = False
    for negated, regex in _dockerignore_rules():
        if any(regex.match(p) for p in prefixes):
            ignored = not negated
    return ignored


def test_docker_pattern_matcher():
    assert _docker_pattern("*.md").match("Tasks.md")
    assert not _docker_pattern("*.md").match("docs/RESULTS.md")
    assert _docker_pattern("**/__pycache__/").match("apm_env/server/__pycache__")
    assert _docker_pattern("**/__pycache__/").match("__pycache__")
    assert _docker_pattern("**/*.py[cod]").match("apm_env/x.pyc")


def _tracked_runtime_files():
    package = REPO_ROOT / "apm_env"
    return sorted(
        p.relative_to(REPO_ROOT).as_posix()
        for p in package.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    )


def test_dockerignore_keeps_what_the_image_needs():
    needed = [
        "pyproject.toml",
        "uv.lock",
        "README.md",
        "openenv.yaml",
        "LICENSE",
        "THIRD_PARTY_NOTICES.md",
        *_tracked_runtime_files(),
    ]
    assert "apm_env/tasks/scenarios/easy.yaml" in needed
    assert [path for path in needed if _docker_ignores(path)] == []


def test_dockerignore_leaves_out_development_files():
    left_out = [
        "tests/test_names.py",
        "tests/golden/easy.json",
        "docs/RESULTS.md",
        "scripts/local_verify.py",
        ".github/workflows/tests.yml",
        "docs/Architecture.md",
        "docs/Problem.md",
        "docs/Reward_Design.md",
        "docs/State_Actions.md",
        "docs/Tasks.md",
        "inference.py",
        ".python-version",
        ".venv/bin/python",
        ".git/HEAD",
        ".env",
        "apm_env/server/__pycache__/app.cpython-312.pyc",
        ".pytest_cache/v/cache/nodeids",
        ".mypy_cache/3.12/apm_env/models.data.json",
        ".ruff_cache/CACHEDIR.TAG",
        ".hypothesis/examples/x",
        "openenv_adaptive_project_manager.egg-info/PKG-INFO",
    ]
    assert [path for path in left_out if not _docker_ignores(path)] == []
