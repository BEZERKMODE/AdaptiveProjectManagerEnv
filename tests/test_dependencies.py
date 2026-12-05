"""Every third-party package the code imports is a declared dependency (plan #65)."""

import ast
import re
import sys
from importlib.metadata import packages_distributions, requires
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
DISTRIBUTION = "openenv-adaptive-project-manager"


def _normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _runtime_requirements() -> set:
    """Names of the installed project's non-extra requirements."""
    names = set()
    for requirement in requires(DISTRIBUTION) or []:
        if "extra ==" in requirement:
            continue
        names.add(_normalize(re.split(r"[\s\[<>=!~;]", requirement, maxsplit=1)[0]))
    return names


def _top_level_imports(path: Path) -> set:
    modules = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            modules.add(node.module.split(".")[0])
    return modules


def _third_party_imports() -> dict:
    """Map each imported third-party module to the files importing it."""
    files = sorted((REPO_ROOT / "apm_env").rglob("*.py")) + [REPO_ROOT / "inference.py"]
    found: dict = {}
    for path in files:
        for module in _top_level_imports(path):
            if module in sys.stdlib_module_names or module == "apm_env":
                continue
            found.setdefault(module, []).append(str(path.relative_to(REPO_ROOT)))
    return found


IMPORTS = _third_party_imports()


def test_the_scan_finds_the_known_imports():
    assert {"openenv", "pydantic", "yaml", "fastapi", "gradio", "pandas", "plotly"} <= set(IMPORTS)


@pytest.mark.parametrize("module", sorted(IMPORTS))
def test_imported_module_is_a_declared_dependency(module):
    distributions = {_normalize(d) for d in packages_distributions().get(module, [])}
    assert distributions, f"{module} (imported by {IMPORTS[module]}) is not installed"
    assert distributions & _runtime_requirements(), (
        f"{module} (imported by {IMPORTS[module]}) comes from {sorted(distributions)}, "
        "which is not a direct dependency in pyproject.toml"
    )
