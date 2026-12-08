# Common development tasks. Run `make help` to list them.
.DEFAULT_GOAL := help
.PHONY: help install install-rl test test-rl coverage lint format typecheck golden verify evaluate docs serve hooks

UV := uv

help:  ## List available targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "  %-12s %s\n", $$1, $$2}'

install:  ## Install the environment with dev tools (pytest, ruff, mypy)
	$(UV) sync --extra dev

install-rl:  ## Install dev tools plus the Gymnasium RL extra
	$(UV) sync --extra dev --extra rl

test:  ## Run the full test suite
	$(UV) run pytest

test-rl:  ## Run the Gymnasium wrapper tests (requires `make install-rl`)
	$(UV) run pytest tests/test_gym_env.py

coverage:  ## Run the test suite with a coverage report
	$(UV) run pytest --cov=apm_env --cov-report=term-missing:skip-covered

lint:  ## Check linting and formatting (same as CI)
	$(UV) run ruff check .
	$(UV) run ruff format --check .

format:  ## Apply ruff fixes and formatting
	$(UV) run ruff check --fix .
	$(UV) run ruff format .

typecheck:  ## Run mypy type-checking (same as CI)
	$(UV) run mypy

golden:  ## Check golden trajectories without modifying them
	$(UV) run python scripts/regen_golden.py

verify:  ## Run scenario registry and log-format checks
	$(UV) run python scripts/local_verify.py

evaluate:  ## Run the built-in policies across all shipped scenarios
	$(UV) run python scripts/evaluate.py

docs:  ## Preview the MkDocs documentation site locally
	$(UV) run --extra docs mkdocs serve

serve:  ## Start the local OpenEnv server + Mission Control dashboard on port 8000
	$(UV) run server

hooks:  ## Install pre-commit hooks
	$(UV)x pre-commit install
