"""docs/API.md is generated from the models and the server app (plan #130)."""

import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _generator():
    spec = importlib.util.spec_from_file_location(
        "gen_api_docs", REPO_ROOT / "scripts" / "gen_api_docs.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_api_reference_is_current():
    generated = _generator().render()
    on_disk = (REPO_ROOT / "docs" / "API.md").read_text(encoding="utf-8")
    assert on_disk == generated, "run: python scripts/gen_api_docs.py"


def test_the_api_reference_covers_every_model_and_endpoint():
    text = (REPO_ROOT / "docs" / "API.md").read_text(encoding="utf-8")
    for heading in ("ProjectAction", "ProjectObservation", "ProjectState", "TaskState"):
        assert f"## {heading}" in text
    for path in ("/reset", "/step", "/tasks", "/version"):
        assert f"`{path}`" in text
    assert "## Policy interface" in text
