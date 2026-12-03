# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html) as described in the
README ("Versioning"). Every entry that changes step rewards or final scores
also names the `SCORING_VERSION` it belongs to.

To release, rename `[Unreleased]` to `[X.Y.Z] - YYYY-MM-DD`, start a new empty
`[Unreleased]` section and push the tag `vX.Y.Z`; the release workflow uses
that section as the GitHub release notes.

## [Unreleased]

### Scoring

- **`SCORING_VERSION` 2.** Scores are now versioned, and every observation
  reports `scoring_version` (top-level field and `metadata`). Version 2 covers
  all score-changing fixes below; scores from earlier code (implicitly
  version 1) are not comparable. Quote the scoring version and the package
  version next to any published score.

### Added

- `GET /tasks` (scenarios with team size, task count, days, events, budget)
  and `GET /version` (package and scoring versions).
- Per-component reward breakdown and the unscaled `raw_reward` in every
  observation.
- Rejected assignments are reported in the observation message.
- Scenario definitions are validated on load (unique ids, dependencies and
  skills that exist, event days in range) and live in YAML files under
  `apm_env/tasks/scenarios/`.
- Key=value server logs with a request id per HTTP request / WebSocket
  connection and an episode id per reset; level from `APM_LOG_LEVEL`.
- `APM_MAX_CONCURRENT_ENVS` sets how many WebSocket sessions the server runs
  at once.
- `uv run server --host/--port` and `python -m apm_env.server.app`.
- Versions from git tags (setuptools-scm); PyPI publishing with trusted
  publishing, GitHub releases from this changelog and deployment to the
  Hugging Face Space, all on a pushed `v*` tag.
- CI: pytest on Python 3.10-3.13, ruff, mypy, a wheel smoke test and a Docker
  image build plus smoke test.

### Changed

- The code is an importable package, `apm_env` (the top-level `models.py`,
  `client.py` and `server/` remain as shims for the checkout). The
  distribution name is `openenv-adaptive-project-manager`.
- Step rewards are `clip(raw / 40, -1, 1)` instead of `clip(raw / 10, -1, 1)`,
  so large completions no longer saturate.
- Completion rewards and the grader use each task's original priority and
  critical flag, not the agent's edits; the budget score uses the original
  budget.
- Stakeholder satisfaction follows the effort delivered on the critical path.
- Partial skill credit comes from an explicit related-skills table.
- Each random mechanic draws from its own seeded stream.
- The simulation is split into engine mixins with id lookups and handler
  registries for events and contingency actions; tuning constants live in a
  `SimConfig` model.
- Docker image: pinned base image and uv, runs as uid 1000, Python health
  check, slimmer build context.

### Fixed

- Overtime: switched off when not requested; the productivity boost no
  longer compounds.
- Cancelled tasks count as resolved and are left out of completion, the
  completion score and the deadlock/stall checks.
- Blocked status stays in sync with dependencies; deferring low-priority work
  is no longer undone and deferred work can end the episode (still undone).
- Burnout: unavailable employees recover, the day-15 burnout-check penalty is
  temporary, and an absent employee's workload is cleared.
- An N-day project gets N working steps; the daily budget is charged per
  available employee; overdue penalties use each task's deadline.
- The skill-match bonus counts each accepted, new assignment once; only
  accepted reassignments are penalized.
- Escalating tasks to critical is limited; emergency funding is granted once
  per episode.
- Contractor skills are set per scenario; the hard scenario's two `task_15`
  tasks have different ids.
- `reset(seed=...)` warns that the seed is ignored (scenarios are fixed);
  environment messages are plain ASCII.
- An unknown `task_id` is a 422 and `POST /step` without a session a 409,
  instead of 500s.
- The concurrent-session limit is read from the environment; `/dashboard` is
  read once at startup.

### Removed

- The unreachable "late" branch of the deadline score.
- `debug_scripts/` (the two still useful scripts moved to `scripts/`) and the
  unused `server/static/index_part1.html`.
