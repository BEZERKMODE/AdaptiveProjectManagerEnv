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

## [0.2.0] - 2026-12-08

### Security

- Pinned all GitHub Actions workflows to immutable commit SHAs, enforced
  minimal workflow permissions, and pinned the `Dockerfile` base image by
  SHA-256 digest.
- Added OpenSSF Scorecard and CodeQL static analysis workflows, enabled
  Dependabot alerts/auto-merge and private vulnerability reporting, and
  upgraded locked dependencies in `uv.lock` to patched releases.
- Added Sigstore build-provenance attestations (`provenance.sigstore.json`)
  and wheel/sdist uploads to GitHub releases.

### Scoring

- **`SCORING_VERSION` 2.** Scores are now versioned, and every observation
  reports `scoring_version` (top-level field and `metadata`). Version 2 covers
  all score-changing fixes below; scores from earlier code (implicitly
  version 1) are not comparable. Quote the scoring version and the package
  version next to any published score.
- Also part of version 2: an episode ended early by a failure (budget
  exhausted, burnout collapse, deadlock, stall) has its remaining days
  settled before grading (running costs charged, stakeholder satisfaction
  updated, no early-finish bonus), so failing early can't score better than
  failing late; the observation reports it in a new `settlement` field.
- Also part of version 2: the final step pays a terminal reward of
  20 x the final score on top of its dense reward (`terminal_score` in the
  breakdown; scaled, not clipped), so the episode return follows the final
  score. Final scores are unchanged.
- Also part of version 2: technical debt is a scenario setting
  (`sim_config: {technical_debt: true}`) instead of a check for the task
  ids `medium` and `hard`, so the aliases `startup_mvp_crunch` and
  `enterprise_migration_crisis` now score exactly like their canonical ids.
  `medium` and `hard` are unchanged, and so are all published baselines.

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
- `apm_env.policies`: a `Policy` interface (`reset`/`act`) with the
  heuristic, a seeded random policy and an idle policy, and `run_episode`.
- `scripts/evaluate.py`: policies x scenarios x seeds, written as JSON and
  CSV with mean, standard deviation, min and max.
- JSONL trajectories (`--trajectories DIR` in `inference.py` and
  `scripts/evaluate.py`; format in `docs/TRAJECTORIES.md`).
- An exploit-policy test suite: degenerate strategies must neither score
  above the heuristic nor earn a larger episode return.
- `inference.py`: a `[STATS]` line per episode counting LLM actions and
  heuristic fallbacks; `--no-fallback`, `--keep-going`; retries with
  backoff and `--model`, `--base-url`, `--temperature`, `--max-tokens`,
  `--timeout`, `--retries`, `--tasks`, `--max-steps`; structured output
  (`--response-format`, a strict JSON schema generated from
  `ProjectAction`, falling back to plain text when the endpoint rejects
  it); optional prompt sections (`--prompt-features dependency_graph
  critical_path events reward_breakdown`); `--in-process` / `--docker`;
  `--verbose`.
- `scripts/prompt_ablation.py` (prompt variants x scenarios) and
  `scripts/benchmark.py` (models from a YAML file plus the built-in
  policies), both runnable with `--dry-run` and no endpoint; the benchmark
  generates `docs/LEADERBOARD.md`, which so far lists only the built-in
  policies.
- Optional simulation mechanics (Phase 6). All are opt-in, turned on by a
  scenario's `sim_config` (or its `stakeholders` key); the shipped
  scenarios turn none on, so their behaviour, scores, golden trajectories
  and `SCORING_VERSION` are unchanged. The LLM prompt and action schema
  describe a mechanic only when it is on.
  - `stochastic_risks`: each risk happens with its `probability` (seeded);
    events may name their risk with `risk_id`.
  - `risk_mitigation`: `ProjectAction.mitigate_risks` pays to scale down a
    known risk's events.
  - `ProjectAction.rest`: give employees a day off (always available).
  - Skill proficiency levels from 0 to 1 (`EmployeeState.skill_levels`),
    and `skill_practice` to raise them by working.
  - `contractor_lead_time` and `contractor_release`
    (`ProjectAction.release_contractor`).
  - `communication_overhead`: a team-wide productivity cost that grows with
    the number of people working.
  - `scope_negotiation`: `ProjectAction.cut_scope` drops a task (or splits
    a started one) for a satisfaction cost; cut tasks count as undelivered
    and forfeit the early-finish bonus, so cutting never beats doing.
  - `quality_tracking`: per-task work quality and bugs that escape at
    release; the final score then gives 10% to a quality score.
  - Several stakeholders (`stakeholders`), each weighting the tasks they
    care about; the satisfaction the grader uses is their
    influence-weighted mean.
  - `partial_observability`: noisy, seeded effort estimates and risks
    hidden until they happen; the grader still uses the true state.
  - `weekends`: a 7-day calendar whose weekend days are not worked but
    count toward the deadline.
- Procedural scenarios (`apm_env/tasks/generator.py`): a whole project
  (task graph, team, budget, timeline, disruptions linked to risks) from a
  seed and difficulty knobs, validated like the YAML files. Task ids
  `generated_easy`, `generated_medium` (alias `generated`),
  `generated_hard` and `generated_expert`; for these `reset(seed=N)` is
  honoured and generates project N.
- Disjoint train and test seed ranges for the generated scenarios
  (`apm_env/tasks/splits.py`) and `scripts/evaluate.py --split train|test
  --n N` to measure generalisation on held-out projects.
- Four hand-authored scenarios: Mobile App Launch (`mobile_app_launch`,
  medium), Data Platform Migration (`data_platform_migration`, hard),
  Security Incident Response (`security_incident_response`, medium) and
  Open-Source 1.0 Release (`open_source_release`, easy), each with an alias,
  baselines in the README and Tasks.md and a column in the leaderboard. The
  medium- and hard-tier ones have technical debt.
- An `expert` generator preset (`generated_expert`): larger, denser and
  tighter than hard, with juniors (`junior_share`, `junior_level`),
  communication overhead and a contractor lead time; its deadline estimate
  accounts for both. Its baselines are a separate table in
  `docs/LEADERBOARD.md` (heuristic 0.493, idle 0.258, random 0.111 over 20
  held-out projects), outside the main table and its mean.
- A curriculum (`apm_env/tasks/curriculum.py`, `CURRICULUM`): every
  scenario and generator preset in four stages from easy to expert, and
  `scripts/evaluate.py --curriculum` to score policies stage by stage. The
  heuristic's stage means fall from stage to stage (0.863, 0.636, 0.537,
  0.493).
- A beam-search planner (`apm_env/solvers`) that searches the real
  environment for completing and high-scoring action sequences, and
  `scripts/solve.py`, which publishes the results with their action
  sequences in `docs/best_known_scores.json`. Five of the seven
  hand-authored scenarios are shown completable; the README lists each
  scenario's best known score as a lower bound on the optimum.
- A Gymnasium wrapper (`apm_env.gym_env`, env id
  `apm_env/ProjectManager-v0`, optional `rl` extra): fixed-size array
  observations, a `MultiDiscrete` action and `action_masks()` for
  sb3-contrib's MaskablePPO. `make_vec_env(n, scenario, split, async_)` builds
  Sync/Async vector envs and `vec_action_masks` stacks their masks.
- RL examples: `examples/train_ppo.py` (MaskablePPO, `--n-envs`, evaluation
  against the baselines on held-out projects) and `examples/grpo_train.py`
  (a TRL GRPO sketch rewarded by the episode score).
- `scripts/benchmark_speed.py`: steps per second of the raw environment and
  the gym wrapper per scenario, with a cProfile mode.
- Text rendering (`apm_env/render.py`, `render_text`): an ASCII Gantt-style
  task table, team status and recent events. The gym wrapper returns it from
  `render()` with `render_mode="ansi"`, and `scripts/play.py` prints a policy
  playing a scenario.
- Mission Control dashboard (Phase 9), all in the Gradio UI at `/web/`
  (Custom tab): a Gantt chart of task progress by day, a replay viewer for
  JSONL trajectories (upload, or pick a file under `outputs/` or
  `APM_TRAJECTORY_DIR`), a dependency graph with the critical path
  highlighted, manual-play controls for rest and (in scenarios that enable
  them) risk mitigation, contractor release and scope cuts, and an
  end-of-game score panel (grader components, quality, settlement, terminal
  reward). The scenario list has every shipped scenario and the generated
  presets with a seed field, and the panels show the scenario's real first
  observation before a reset.
- Accessibility and phone layout: WCAG AA text contrast, status in words and
  shapes as well as colour, labelled controls, visible focus, reduced-motion
  support and a stacked layout at about 380px; see `docs/ACCESSIBILITY.md`
  for what was checked and what needs a manual look.
- Community files (Phase 10): `CONTRIBUTING.md` (setup with uv, checks, the
  golden-trajectory and exploit-suite rules, the `Scoring change: yes` and
  `SCORING_VERSION` policy), issue templates (bug, feature, scenario
  proposal, research question), a pull request template with a scoring-change
  checklist, `CODE_OF_CONDUCT.md` (Contributor Covenant 2.1), `SECURITY.md`
  (GitHub private vulnerability reporting), `ROADMAP.md`, `MAINTAINERS.md`,
  `CITATION.cff`, `Makefile`, `.github/CODEOWNERS`, Dependabot for uv and
  GitHub Actions (weekly, grouped, with patch/minor auto-merge), and label and
  milestone definitions with a manually dispatched label-sync workflow.
- Security & contributor automation workflows: OpenSSF Scorecard
  (`.github/workflows/scorecard.yml`), CodeQL static analysis
  (`.github/workflows/codeql.yml`), first-time contributor welcome
  (`welcome.yml`), `/take` issue claiming (`issue-assign.yml`), duplicate-PR
  detection (`pr-duplicates.yml`), Dependabot patch/minor auto-merge
  (`dependabot-automerge.yml`), Hugging Face Space keepalive
  (`hf-space-keepalive.yml`), and SHA-pinned GitHub Actions across all
  workflows.
- One documentation site: `mkdocs.yml` (mkdocs-material, new `docs` extra) and
  a `docs` workflow that builds it with `--strict` and deploys to GitHub Pages
  from `main` (the maintainer enables Pages first). `docs/API.md` is generated
  from the pydantic models, the server's OpenAPI paths and the `Policy`
  interface by `scripts/gen_api_docs.py`; a test fails when it is stale.
- Tutorial notebook `examples/first_policy.ipynb` ("Write your first
  policy"); a test runs its code cells.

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
- `inference.py` runs the environment in-process unless `LOCAL_IMAGE_NAME`
  or `IMAGE_NAME` names a Docker image; stdout carries only the structured
  log lines (the CEO email is printed on stderr with `--verbose`).
- The heuristic policy is burnout-aware: it never assigns an employee with
  no matching skill, rests employees from burnout 0.6 and avoids team
  collapse (easy 0.893, medium 0.628, hard 0.425 under version 2).
- The README, Tasks.md and docs/RESULTS.md baseline scores are regenerated
  with `scripts/evaluate.py`; the earlier Qwen 2.5-72B numbers are kept but
  marked historical (scoring version 1) and not comparable.
- Building observations copies tasks and risks directly instead of
  re-validating a dump, about 20% more raw-environment steps per second with
  identical observations and scores.
- `Problem.md`, `Architecture.md`, `Tasks.md`, `State_Actions.md` and
  `Reward_Design.md` moved from the repository root into `docs/` (links in the
  README and code comments updated). The README was checked against the code:
  scenario names, project tree, the vectorized Gymnasium helper, text rendering
  and the reward range are corrected, and `docs/RESULTS.md` says up front that
  only section 9.0 is current.

### Fixed

- The scenario aliases `startup_mvp_crunch` and `enterprise_migration_crisis`
  never had technical debt (it was keyed on the task id); see Scoring.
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
- `inference.py`: days the heuristic played instead of the LLM are
  reported; an episode cut short by the step limit is scored by the real
  grader instead of `mean(reward) + 0.5`; a failed episode exits non-zero
  instead of silently scoring 0; replies are validated against
  `ProjectAction` (unknown keys are parse errors).
- The LLM system prompt stated wrong mechanics (e.g. a coordination tax of
  "80% with 2, 60% with 3+"; it is about 87% and 77% per worker); its
  numbers are now generated from the simulation's constants.
- `inference.py` without an API key printed a raw `openai.OpenAIError`
  traceback; it now says which variables to set, points at the key-free
  `scripts/evaluate.py` and exits with status 2.

### Removed

- The static dashboard page (`apm_env/server/static/index.html`). It called
  `/reset` and `/step` over plain HTTP, where every request builds a fresh
  environment, so it could not play a whole episode. `GET /dashboard` now
  redirects (307) to the Gradio dashboard at `/web/`; `build_app` no longer
  takes `dashboard_file`.
- The unreachable "late" branch of the deadline score.
- `debug_scripts/` (the two still useful scripts moved to `scripts/`) and the
  unused `server/static/index_part1.html`.
