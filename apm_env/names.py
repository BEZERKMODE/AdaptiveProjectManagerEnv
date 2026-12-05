"""
The project's names, one per context.

They legitimately differ (PyPI and Python naming rules, OpenEnv/Docker
conventions), but each context uses exactly one of them; tests/test_names.py
checks pyproject.toml, openenv.yaml, the Dockerfile and .env.example against
these values. README "Names" has the same table.
"""

# What you `pip install` and look up with importlib.metadata (pyproject
# [project].name). OpenEnv environments are published as openenv-<env name>.
DISTRIBUTION_NAME = "openenv-adaptive-project-manager"

# What you import.
IMPORT_NAME = "apm_env"

# The environment's name: openenv.yaml `name`, the env_name given to OpenEnv's
# create_app, the Docker image and the `openenv push` repo.
ENV_NAME = "adaptive-project-manager"

# Local Docker image used by inference.py and the scripts unless overridden
# (LOCAL_IMAGE_NAME in .env).
DEFAULT_IMAGE = f"{ENV_NAME}:latest"
