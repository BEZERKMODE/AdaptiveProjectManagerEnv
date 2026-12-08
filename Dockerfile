# Multi-stage build using openenv-base
# This Dockerfile is flexible and works for both:
# - In-repo environments (with local OpenEnv sources)
# - Standalone environments (with openenv from PyPI/Git)
# The build script (openenv build) handles context detection and sets appropriate build args.

# Base image, pinned so a rebuild gets the same Python and system packages.
# openenv-base publishes no version tags, only `latest` and one `sha-<commit>`
# tag per OpenEnv build; this is the sha tag `latest` pointed to when it was
# pinned (same digest). The image only supplies Python 3.11 and the OS: the
# app's dependencies, openenv-core included, come from uv.lock. To bump, pick
# a newer sha-* tag from
#   https://github.com/orgs/meta-pytorch/packages/container/package/openenv-base
# or override it per build: docker build --build-arg BASE_IMAGE=<image> .
ARG BASE_IMAGE=ghcr.io/meta-pytorch/openenv-base:sha-d2099e0@sha256:7a72511dd24be408de2b2f5af1d4fa0b2d2882bfd8a9730648968e216b61a819
FROM ${BASE_IMAGE} AS builder

WORKDIR /app

# Ensure git is available (required for installing dependencies from VCS)
RUN apt-get update && \
    apt-get install -y --no-install-recommends git python3-venv && \
    rm -rf /var/lib/apt/lists/*

# Build argument to control whether we're building standalone or in-repo
ARG BUILD_MODE=in-repo
ARG ENV_NAME=adaptive-project-manager

# Package version (reported by GET /version). setuptools-scm reads it from the
# git tag, but the build context has no .git, so it is passed in: the Hugging
# Face deploy sets the Space variable APM_VERSION (Spaces hand variables to the
# build as build arguments); without it the image reports 0.0.0+unknown.
ARG APM_VERSION=0.0.0+unknown
ENV SETUPTOOLS_SCM_PRETEND_VERSION_FOR_OPENENV_ADAPTIVE_PROJECT_MANAGER=${APM_VERSION}

# Build the venv on the base image's Python: the runtime stage has only that
# one, so a Python uv downloaded here would be missing there. Fail instead.
ENV UV_PYTHON_DOWNLOADS=never

# Copy environment code (always at root of build context)
COPY . /app/env

# For in-repo builds, openenv is already vendored in the build context
# For standalone builds, openenv will be installed via pyproject.toml
WORKDIR /app/env

# uv, pinned to the version that wrote uv.lock, copied from Astral's image
# rather than piped from an install script. /usr/local/bin is where
# openenv-base keeps its own (older) uv, so this one replaces it.
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /uvx /usr/local/bin/

# Install dependencies using uv sync
# If uv.lock exists, use it; otherwise resolve on the fly
RUN --mount=type=cache,target=/root/.cache/uv \
    rm -rf .venv && \
    if [ -f uv.lock ]; then \
        uv sync --frozen --no-install-project --no-editable; \
    else \
        uv sync --no-install-project --no-editable; \
    fi

RUN --mount=type=cache,target=/root/.cache/uv \
    if [ -f uv.lock ]; then \
        uv sync --frozen --no-editable; \
    else \
        uv sync --no-editable; \
    fi

# Final runtime stage
FROM ${BASE_IMAGE}

# The server runs as an unprivileged user. uid 1000 is the uid Hugging Face
# Spaces runs containers as, so the image behaves the same there and locally.
ARG APP_UID=1000
RUN useradd --create-home --uid ${APP_UID} --user-group app

WORKDIR /app

# Copy the virtual environment from builder
COPY --from=builder --chown=${APP_UID}:${APP_UID} /app/env/.venv /app/.venv

# Copy the environment code
COPY --from=builder --chown=${APP_UID}:${APP_UID} /app/env /app/env

RUN chown ${APP_UID}:${APP_UID} /app
USER ${APP_UID}
# Libraries that cache under $HOME (Gradio, Hugging Face) write to the user's
# home directory, not /root.
ENV HOME=/home/app

# Set PATH to use the virtual environment
ENV PATH="/app/.venv/bin:$PATH"

# Set PYTHONPATH so imports work correctly
ENV PYTHONPATH="/app/env"

ENV ENABLE_WEB_INTERFACE=true

# Health check, in Python: the image is not guaranteed to have curl.
# urlopen raises (non-zero exit) on a connection error or a non-2xx status.
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"]

EXPOSE 8000

# Run the FastAPI server
# The module path is constructed to work with the /app/env structure
CMD ["sh", "-c", "cd /app/env && uvicorn apm_env.server.app:app --host 0.0.0.0 --port 8000"]
