# Contributing

Thanks for your interest in the Adaptive Project Manager environment. This
page covers how to set up, what must pass before a pull request, and the rules
that protect the benchmark's scores.

By taking part you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Finding an issue to work on

- **New to RL or this codebase?** Start with
  [`examples/first_policy.ipynb`](examples/first_policy.ipynb), check
  [ROADMAP.md](ROADMAP.md), and look through open
  [`good first issue`](https://github.com/VirusHacks/AdaptiveProjectManagerEnv/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
  tickets.
- **Claiming an issue:** comment `/take` on any open, unassigned issue to have
  it assigned to you automatically. That lets other contributors see it is in
  progress and avoids duplicate pull requests.
- **Questions or ideas:** start a thread in
  [GitHub Discussions](https://github.com/VirusHacks/AdaptiveProjectManagerEnv/discussions).
- **Governance & review areas:** see [MAINTAINERS.md](MAINTAINERS.md).
- **Adding a policy, scenario, RL algorithm, or mechanic?** See [`docs/EXTENDING.md`](docs/EXTENDING.md) for step-by-step recipes.

## Setup

The project uses [uv](https://docs.astral.sh/uv/) and is developed on Python
3.12 (3.10 to 3.13 are tested in CI).

```bash
git clone https://github.com/VirusHacks/AdaptiveProjectManagerEnv
cd AdaptiveProjectManagerEnv
uv sync --python 3.12 --extra dev
```

Optional extras (install only what you need):

| Extra | What it is for |
| --- | --- |
| `dev` | pytest, hypothesis, ruff, mypy: everything below |
| `rl` | the Gymnasium wrapper `apm_env.gym_env` (tests that need it skip without it) |
| `rl-train` | `examples/train_ppo.py` (MaskablePPO; pulls in PyTorch) |
| `llm-train` | `examples/grpo_train.py` (TRL's GRPOTrainer; needs a GPU in practice) |
| `docs` | the mkdocs site (`mkdocs serve`, `mkdocs build --strict`) |

Combine them with repeated flags, for example `uv sync --extra dev --extra rl`.

## Checks to run before opening a pull request

```bash
uv run pytest                                  # tests (or: make test)
uv run ruff check . && uv run ruff format --check .   # lint and formatting (or: make lint)
uv run mypy                                    # strict for apm_env, lenient for the UI and inference.py (or: make typecheck)
uv run python scripts/local_verify.py          # scenario registry and log format (or: make verify)
uv run python scripts/regen_golden.py          # golden trajectories: every line must say SAME (or: make golden)
uvx pre-commit install                         # optional: ruff and whitespace checks on each commit (or: make hooks)
```

Run `make help` to see all available developer shortcuts.

CI runs the same checks (`.github/workflows/`). ruff and mypy are pinned in
`pyproject.toml`, so local runs and CI agree.

Tests run without an LLM, Docker or network. Please keep it that way: use the
stub clients in `tests/test_inference.py` rather than calling a real endpoint.

## Golden trajectories

`tests/golden/*.json` hold a fixed action script per scenario with every step
reward and the final state and score. `tests/test_golden.py` fails when the
simulation no longer reproduces them.

- `scripts/regen_golden.py` only checks; it writes nothing.
- Use `--write` only after an **intended** change to the simulation or scoring.
  Review the diff of `tests/golden/` and explain it in the commit message.
- If a test fails and you did not mean to change behaviour, fix the code, not
  the golden files.

## Exploit suite

`tests/test_exploit_policies.py` runs scripted degenerate policies (spamming
escalations, reassigning in a loop, ...) and requires that none of them beats
the heuristic. **Never weaken, skip or loosen these tests to make a change
pass.** If a change lets an exploit pay, the change is wrong, or the reward
needs a fix (which is a scoring change, see below). New mechanics should come
with an exploit test that tries to abuse them.

## Scoring changes

Scores are only comparable within one `SCORING_VERSION`
(`apm_env/graders/version.py`). A pull request that changes step rewards or
final scores must:

1. bump `SCORING_VERSION` and add a line to the version history in
   `apm_env/graders/version.py`;
2. regenerate the golden files with `--write` and say why;
3. re-run the baselines (`scripts/evaluate.py`, and `scripts/benchmark.py` for
   the leaderboard in `docs/`) and update `docs/leaderboard.json`,
   `docs/best_known_scores.json` and the README's baseline table;
4. put `Scoring change: yes` in the commit message and tick the scoring box in
   the pull request template (maintainers add the `scoring-change` label);
5. note it in [CHANGELOG.md](CHANGELOG.md). A scoring change is at least a
   minor release (see "Versioning" in the README).

Changes that leave every score unchanged do not touch `SCORING_VERSION`.
If unsure, run `scripts/regen_golden.py`: any difference means scores moved.

## Commits and pull requests

- One focused change per commit, with a message that explains **why**.
- Format: `<type>(<scope>): <summary>`, for example
  `fix(budget): refuse an assignment that exceeds the budget`. Types in use:
  `feat`, `fix`, `docs`, `test`, `perf`, `refactor`, `build`, `ci`, `chore`, `example`.
- Add an entry under `[Unreleased]` in [CHANGELOG.md](CHANGELOG.md) for any
  user-visible change.
- Documentation lives in `docs/` and is published with mkdocs; run
  `uv run --extra docs mkdocs build --strict` after changing it. `docs/API.md` is
  generated: after changing a model or an endpoint, run
  `uv run python scripts/gen_api_docs.py` (a test fails when it is stale).
- Open the pull request against `main` and fill in the template.
  Scenario ideas have their own issue template.

## Reporting problems

Use the issue templates for bugs, features and scenario proposals. For
security problems follow [SECURITY.md](SECURITY.md) instead of opening a
public issue.

## Maintainers

One-time and occasional repository settings that files in the repository cannot
switch on by themselves:

- **Labels.** `.github/labels.yml` defines the labels (kinds, `scoring-change`,
  `area:*` and `phase:*`). To apply them, run the "sync labels" workflow from the
  Actions tab (manual dispatch); it creates or updates labels and deletes none.
- **Milestones.** `.github/milestones.yml` lists one milestone per roadmap phase;
  create them under Issues > Milestones.
- **Documentation site.** Settings > Pages > Source: "GitHub Actions"; the `docs`
  workflow then deploys on every push to `main`.
- **Security reports.** Enable private vulnerability reporting under Settings >
  Code security (SECURITY.md relies on it).
- **Code owners.** `.github/CODEOWNERS` requests a review from `@VirusHacks`
  on every pull request; require code-owner review in the branch protection rules
  if you want it enforced.
