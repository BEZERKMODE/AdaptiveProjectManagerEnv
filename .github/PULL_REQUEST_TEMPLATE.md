## What and why

<!-- What does this change, and why? Link the issue if there is one. -->

## Checklist

- [ ] `uv run pytest` passes
- [ ] `uv run ruff check .`, `uv run ruff format --check .` and `uv run mypy` are clean
- [ ] `python scripts/regen_golden.py` says SAME for every scenario (or the golden files were rewritten on purpose and the diff is explained below)
- [ ] The exploit-policy tests (`tests/test_exploit_policies.py`) are unchanged or only strengthened
- [ ] New behaviour has tests
- [ ] Docs and `CHANGELOG.md` (`[Unreleased]`) are updated for user-visible changes

## Scoring change

- [ ] **Scoring change: yes**. This changes step rewards or final scores. I bumped `SCORING_VERSION`, added its history line, regenerated the golden files, re-ran the baselines and updated the leaderboard and README numbers (see CONTRIBUTING.md). A maintainer will add the `scoring-change` label.
- [ ] Scoring change: no

<!-- If yes, summarise which scores moved and by how much: -->
