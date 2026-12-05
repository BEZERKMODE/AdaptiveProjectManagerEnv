"""Versioning and release workflows, checked statically (plan #78-#80).

Nothing here talks to PyPI, GitHub or Hugging Face; the workflows only run on
a pushed v* tag.
"""

import re
import sys
from pathlib import Path

import pytest
import yaml

from apm_env.names import DISTRIBUTION_NAME

if sys.version_info >= (3, 11):
    import tomllib
else:  # pytest depends on tomli before 3.11
    import tomli as tomllib

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
PRETEND_VERSION_VAR = "SETUPTOOLS_SCM_PRETEND_VERSION_FOR_" + re.sub(
    r"[^A-Z0-9]", "_", DISTRIBUTION_NAME.upper()
)


def _workflow(name):
    data = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    # YAML 1.1 reads the bare key `on` as True.
    data["on"] = data.pop(True, data.get("on"))
    return data


def _pyproject():
    return tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def test_version_comes_from_git_tags():
    pyproject = _pyproject()
    assert "version" not in pyproject["project"]
    assert pyproject["project"]["dynamic"] == ["version"]
    assert any(r.startswith("setuptools-scm") for r in pyproject["build-system"]["requires"])
    assert "tool" in pyproject and "setuptools_scm" in pyproject["tool"]
    # No fallback: it would also replace the 0.1.devN base of an untagged checkout.
    assert "fallback_version" not in pyproject["tool"]["setuptools_scm"]
    cache_keys = pyproject["tool"]["uv"]["cache-keys"]
    assert {"git": {"commit": True, "tags": True}} in cache_keys
    assert {"env": PRETEND_VERSION_VAR} in cache_keys


def test_docker_build_gets_its_version_from_apm_version():
    dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    builder = dockerfile.split("\nFROM ", 2)[1]  # first stage only
    assert re.search(r"^ARG APM_VERSION=0\.0\.0\+unknown$", builder, re.M)
    assert f"ENV {PRETEND_VERSION_VAR}=${{APM_VERSION}}" in builder


@pytest.mark.parametrize("name", ["publish.yml", "release.yml"])
def test_release_workflows_run_only_on_version_tags(name):
    triggers = _workflow(name)["on"]
    assert set(triggers) == {"push"}
    assert triggers["push"] == {"tags": ["v*"]}


def test_publish_uses_trusted_publishing():
    workflow = _workflow("publish.yml")
    assert workflow["permissions"] == {"contents": "read"}
    build, pypi = workflow["jobs"]["build"], workflow["jobs"]["pypi"]

    checkout = build["steps"][0]
    assert checkout["uses"].startswith("actions/checkout@")
    assert checkout["with"]["fetch-depth"] == 0  # setuptools-scm needs the tag

    assert pypi["needs"] == "build"
    assert pypi["environment"]["name"] == "pypi"
    assert pypi["permissions"] == {"id-token": "write"}
    publish = pypi["steps"][-1]
    assert publish["uses"] == "pypa/gh-action-pypi-publish@release/v1"
    assert "with" not in publish  # no password / API token: OIDC only
    # Only the publishing job can mint an OIDC token.
    assert "permissions" not in build


def test_release_workflow_creates_the_release_from_the_changelog():
    workflow = _workflow("release.yml")
    assert workflow["permissions"] == {"contents": "read"}
    job = workflow["jobs"]["github-release"]
    assert job["permissions"] == {"contents": "write"}
    script = "\n".join(step.get("run", "") for step in job["steps"])
    assert "scripts/changelog_section.py" in script
    assert "gh release create" in script and "--verify-tag" in script
