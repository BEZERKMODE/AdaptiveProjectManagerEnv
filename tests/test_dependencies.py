"""Every third-party package the code imports is a declared dependency (plan #65)."""

import ast
import re
import sys
from importlib.metadata import distributions, requires
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
DISTRIBUTION = "openenv-adaptive-project-manager"


def _normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def packages_distributions() -> dict:
    """
    Map each top-level module to the distributions providing it.

    ``importlib.metadata.packages_distributions`` only reads ``top_level.txt``
    before Python 3.12, which e.g. fastapi and pydantic do not ship, so this
    also derives the names from each distribution's installed files.
    """
    found: dict = {}
    for dist in distributions():
        name = dist.metadata["Name"]
        if not name:
            continue
        tops = set((dist.read_text("top_level.txt") or "").split())
        for file in dist.files or []:
            top = file.parts[0]
            if top.endswith(".py"):
                top = top[:-3]
            if top.isidentifier() and not top.endswith((".dist-info", ".data")):
                tops.add(top)
        for top in tops:
            found.setdefault(top, []).append(name)
    return found


# Modules that only work with an optional extra installed: path -> extra.
# Their imports must be declared in that extra instead of the core
# dependencies (plan #114).
OPTIONAL_FILES = {"apm_env/gym_env.py": "rl"}


def _requirements(extra=None) -> set:
    """Names of the installed project's core requirements, or those of ``extra``."""
    names = set()
    for requirement in requires(DISTRIBUTION) or []:
        marker = re.search(r"extra\s*==\s*['\"]([^'\"]+)['\"]", requirement)
        if (marker.group(1) if marker else None) != extra:
            continue
        names.add(_normalize(re.split(r"[\s\[<>=!~;]", requirement, maxsplit=1)[0]))
    return names


def _runtime_requirements() -> set:
    """Names of the installed project's non-extra requirements."""
    return _requirements()


def _top_level_imports(path: Path) -> set:
    modules = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            modules.add(node.module.split(".")[0])
    return modules


def _third_party_imports(optional=False) -> dict:
    """
    Map each imported third-party module to the files importing it: those of
    the core files, or with ``optional`` those of OPTIONAL_FILES.
    """
    files = sorted((REPO_ROOT / "apm_env").rglob("*.py")) + [REPO_ROOT / "inference.py"]
    found: dict = {}
    for path in files:
        if (path.relative_to(REPO_ROOT).as_posix() in OPTIONAL_FILES) != optional:
            continue
        for module in _top_level_imports(path):
            if module in sys.stdlib_module_names or module == "apm_env":
                continue
            found.setdefault(module, []).append(str(path.relative_to(REPO_ROOT)))
    return found


DISTRIBUTIONS = packages_distributions()
IMPORTS = _third_party_imports()


def test_the_scan_finds_the_known_imports():
    assert {"openenv", "pydantic", "yaml", "fastapi", "gradio", "pandas", "plotly"} <= set(IMPORTS)


@pytest.mark.parametrize("module", sorted(IMPORTS))
def test_imported_module_is_a_declared_dependency(module):
    distributions = {_normalize(d) for d in DISTRIBUTIONS.get(module, [])}
    assert distributions, f"{module} (imported by {IMPORTS[module]}) is not installed"
    assert distributions & _runtime_requirements(), (
        f"{module} (imported by {IMPORTS[module]}) comes from {sorted(distributions)}, "
        "which is not a direct dependency in pyproject.toml"
    )


OPTIONAL_IMPORTS = _third_party_imports(optional=True)


def test_the_scan_finds_the_optional_imports():
    assert {"gymnasium", "numpy"} <= set(OPTIONAL_IMPORTS)


@pytest.mark.parametrize("module", sorted(OPTIONAL_IMPORTS))
def test_optional_module_is_declared_in_its_extra(module):
    """Checked without the extra installed too (then by the module's own name)."""
    extras = {OPTIONAL_FILES[path] for path in OPTIONAL_IMPORTS[module]}
    distributions = {_normalize(d) for d in DISTRIBUTIONS.get(module, [])}
    candidates = distributions or {_normalize(module)}
    for extra in extras:
        assert candidates & _requirements(extra), (
            f"{module} (imported by {OPTIONAL_IMPORTS[module]}) is not declared in the "
            f"{extra!r} extra in pyproject.toml"
        )
