# Maintainers

| GitHub | Areas |
| --- | --- |
| [@VirusHacks](https://github.com/VirusHacks) | Project account: releases, repository settings, licensing, security and policy files |
| [@Dash10107](https://github.com/Dash10107) | Environment dynamics, scenarios, graders, RL tooling and evaluation |
| [@wizardsWeb](https://github.com/wizardsWeb) | Server, Docker, live Hugging Face Space and Mission Control dashboard |

Review requests are routed automatically by [`.github/CODEOWNERS`](.github/CODEOWNERS).

## How changes are accepted

- Every change goes through a pull request against `main`. Nothing is pushed directly to `main`.
- Pull requests are squash-merged once required CI checks pass (`ruff`, `mypy`, `pytest` across
  Python 3.10–3.13 + `rl` extra, wheel smoke test, Docker smoke test, and strict MkDocs build).
- **Changes that affect benchmark scores** (simulation mechanics, rewards, graders, or shipped
  scenario YAML files) must follow the scoring-change protocol in
  [`CONTRIBUTING.md`](CONTRIBUTING.md): bump `SCORING_VERSION`, regenerate golden trajectories
  deliberately, update baseline/leaderboard tables, and explain the score delta.
- Security policy, workflow, and licensing changes require review from `@VirusHacks`.

## Decisions

Design questions that alter the benchmark—such as observation/action spaces, seed splits, or
`SCORING_VERSION`—are discussed in a GitHub Issue or
[GitHub Discussion](https://github.com/VirusHacks/AdaptiveProjectManagerEnv/discussions) before
implementation and recorded in [`CHANGELOG.md`](CHANGELOG.md).

## Becoming a maintainer

Contributors with a track record of thoughtful pull requests or reviews in an area may be invited
to help maintain it. Open a
[Discussion](https://github.com/VirusHacks/AdaptiveProjectManagerEnv/discussions) if you'd like
to get more involved.
