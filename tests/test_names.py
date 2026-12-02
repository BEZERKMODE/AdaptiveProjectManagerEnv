"""Each context uses the one name defined in apm_env/names.py (plan #66)."""

import re
from pathlib import Path

import yaml

from apm_env.names import DEFAULT_IMAGE, DISTRIBUTION_NAME, ENV_NAME, IMPORT_NAME

REPO_ROOT = Path(__file__).resolve().parent.parent


def _read(name: str) -> str:
    return (REPO_ROOT / name).read_text(encoding="utf-8")


def test_distribution_is_the_openenv_prefixed_env_name():
    assert DISTRIBUTION_NAME == f"openenv-{ENV_NAME}"
    assert DEFAULT_IMAGE == f"{ENV_NAME}:latest"


def test_pyproject_uses_the_distribution_and_import_names():
    pyproject = _read("pyproject.toml")
    project = pyproject.split("[project]", 1)[1]
    assert re.search(r'^name = "(.+)"$', project, re.M).group(1) == DISTRIBUTION_NAME
    assert re.search(r'^server = "(.+)"$', pyproject, re.M).group(1).startswith(f"{IMPORT_NAME}.")
    assert re.search(r'^include = \["(.+)\*"\]$', pyproject, re.M).group(1) == IMPORT_NAME


def test_openenv_yaml_uses_the_env_name():
    spec = yaml.safe_load(_read("openenv.yaml"))
    assert spec["name"] == ENV_NAME
    assert spec["app"].startswith(f"{IMPORT_NAME}.")


def test_dockerfile_uses_the_env_name():
    dockerfile = _read("Dockerfile")
    assert re.search(r"^ARG ENV_NAME=(.+)$", dockerfile, re.M).group(1) == ENV_NAME
    assert f"uvicorn {IMPORT_NAME}.server.app:app" in dockerfile


def test_env_example_uses_the_default_image():
    env_example = _read(".env.example")
    assert re.search(r"^LOCAL_IMAGE_NAME=(.+)$", env_example, re.M).group(1) == DEFAULT_IMAGE
