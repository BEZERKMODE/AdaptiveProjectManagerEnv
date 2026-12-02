"""`uv run server --host ... --port ...` (plan #77)."""

import subprocess
import sys
from pathlib import Path

import pytest
import uvicorn

import server.app as shim
from apm_env.server import app as app_module
from apm_env.server.app import DEFAULT_HOST, DEFAULT_PORT, main, parse_args

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def runs(monkeypatch):
    """Record uvicorn.run calls instead of starting a server."""
    calls = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: calls.append((app, kwargs)))
    return calls


def test_defaults():
    args = parse_args([])
    assert (args.host, args.port) == (DEFAULT_HOST, DEFAULT_PORT) == ("0.0.0.0", 8000)


def test_host_and_port():
    args = parse_args(["--host", "127.0.0.1", "--port", "8001"])
    assert (args.host, args.port) == ("127.0.0.1", 8001)


@pytest.mark.parametrize("port", ["0", "65536", "-1", "http"])
def test_invalid_port_is_rejected(port, capsys):
    with pytest.raises(SystemExit) as excinfo:
        parse_args(["--port", port])
    assert excinfo.value.code == 2
    assert "--port" in capsys.readouterr().err


def test_unknown_argument_is_rejected():
    with pytest.raises(SystemExit):
        parse_args(["--workers", "4"])


def test_main_runs_uvicorn_with_the_arguments(runs):
    main(["--host", "127.0.0.1", "--port", "8001"])
    assert runs == [(app_module.app, {"host": "127.0.0.1", "port": 8001})]


def test_console_script_reads_the_command_line(runs, monkeypatch):
    """The `server` console script calls main() with no arguments."""
    monkeypatch.setattr(sys, "argv", ["server", "--port", "8001"])
    main()
    assert runs == [(app_module.app, {"host": "0.0.0.0", "port": 8001})]


def test_root_shim_delegates(runs):
    shim.main(["--port", "8002"])
    assert runs == [(app_module.app, {"host": "0.0.0.0", "port": 8002})]
    assert shim.app is app_module.app


def test_help_lists_host_and_port():
    result = subprocess.run(
        [sys.executable, "-m", "server.app", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert "--host" in result.stdout and "--port" in result.stdout
