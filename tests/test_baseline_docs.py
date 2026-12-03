"""The baseline scores quoted in the docs are the measured ones (plan #93).

docs/leaderboard.json holds the built-in policies' scores, and
tests/test_benchmark.py checks it against a fresh run; these tests check that
the README and docs/Tasks.md quote the same numbers, so a change to the simulation
or the scoring can't leave stale baselines in the docs.
"""

import json
from pathlib import Path

import pytest

from apm_env.tasks import SHIPPED_SCENARIOS

REPO_ROOT = Path(__file__).resolve().parent.parent
SCENARIOS = SHIPPED_SCENARIOS
# The README's main table has the original three; a second table ("More
# scenarios") has the ones added after them, in SHIPPED_SCENARIOS order.
README_TABLES = (SCENARIOS[:3], SCENARIOS[3:])


def _scores():
    data = json.loads((REPO_ROOT / "docs" / "leaderboard.json").read_text(encoding="utf-8"))
    return {row["label"]: row["scores"] for row in data["rows"] if row["kind"] == "baseline"}


def _cell(cell, bold=False):
    if cell["episodes"] > 1:
        return f"{cell['mean']:.3f} ± {cell['std']:.3f}"
    text = f"{cell['mean']:.3f}"
    return f"**{text}**" if bold else text


@pytest.mark.parametrize(
    "policy, label, bold",
    [
        ("random", "Random (seeds 0–9)", False),
        ("idle", "Idle (never acts)", False),
        ("heuristic", "Heuristic", True),
    ],
)
def test_the_readme_baseline_tables_are_current(policy, label, bold):
    scores = _scores()[policy]
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    for scenarios in README_TABLES:
        if not scenarios:
            continue
        row = f"| {label} | " + " | ".join(_cell(scores[s], bold) for s in scenarios) + " |"
        assert row in readme, scenarios


@pytest.mark.parametrize(
    "policy, label",
    [
        ("random", "Random (seeds 0–9)"),
        ("idle", "Idle (never acts)"),
        ("heuristic", "Heuristic baseline"),
    ],
)
def test_the_tasks_doc_baselines_are_current(policy, label):
    tasks_md = (REPO_ROOT / "docs" / "Tasks.md").read_text(encoding="utf-8")
    sections = tasks_md.split("### Baseline Performance")[1:]
    assert len(sections) == len(SCENARIOS)
    scores = _scores()[policy]
    for scenario, section in zip(SCENARIOS, sections):
        assert f"| {label} | {_cell(scores[scenario])} |" in section, scenario
