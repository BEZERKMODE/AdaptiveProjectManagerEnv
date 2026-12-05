"""
Golden-trajectory tests (plan #47).

Replays each scenario's stored action script and compares every step's
reward and the final state and score with tests/golden/<scenario>.json. A
failure means the simulation or scoring changed. If that change is
intended, regenerate with `python scripts/regen_golden.py --write`, review
the diff and announce it in the commit (see the script's docstring).
"""

import pytest

from apm_env.graders import SCORING_VERSION
from tests.golden_trajectories import SCENARIOS, differences, golden_path, load, play

HOW_TO_REGENERATE = (
    "If this change is intended, run `python scripts/regen_golden.py --write`, review the "
    "diff of tests/golden/ and announce the change in the commit message."
)


@pytest.mark.parametrize("task_id", SCENARIOS)
def test_golden_file_exists(task_id):
    assert golden_path(task_id).exists(), HOW_TO_REGENERATE


@pytest.mark.parametrize("task_id", SCENARIOS)
def test_golden_trajectory_is_reproduced(task_id):
    golden = load(task_id)
    actual = play(task_id, golden["actions"])

    diffs = differences(golden, actual)
    assert not diffs, (
        f"{task_id}: {len(diffs)} difference(s) from the golden trajectory:\n  "
        + "\n  ".join(diffs[:20])
        + f"\n{HOW_TO_REGENERATE}"
    )


@pytest.mark.parametrize("task_id", SCENARIOS)
def test_golden_files_use_the_current_scoring_version(task_id):
    assert load(task_id)["scoring_version"] == SCORING_VERSION, HOW_TO_REGENERATE


def test_differences_reports_changed_values():
    golden = {"steps": [{"reward": 0.25, "done": False}], "final": {"final_score": 0.5}}
    rounding = {"steps": [{"reward": 0.25 + 1e-13, "done": False}], "final": {"final_score": 0.5}}
    changed = {"steps": [{"reward": 0.25, "done": True}], "final": {"final_score": 0.6}}

    assert differences(golden, golden) == []
    assert differences(golden, rounding) == []
    assert differences(golden, changed) == [
        "final.final_score: 0.5 != 0.6",
        "steps[0].done: False != True",
    ]
