"""examples/train_ppo.py (plan #116); needs the rl-train extra."""

import csv
import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("gymnasium")
pytest.importorskip("sb3_contrib")

SCRIPT = Path(__file__).resolve().parent.parent / "examples" / "train_ppo.py"


def load_script():
    spec = importlib.util.spec_from_file_location("train_ppo", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_eval_episodes_use_the_test_split():
    script = load_script()
    episodes = script.eval_episodes(["easy", "generated_easy"], projects=2)
    assert episodes == [
        ("easy", None),
        ("generated_easy", 1_000_000),
        ("generated_easy", 1_000_001),
    ]


def test_curriculum_stage_adds_its_scenarios():
    script = load_script()
    args = script.parse_args(["--scenario", "easy", "--curriculum-stage", "easy"])
    assert args.task_ids == ["easy", "open_source_release", "generated_easy"]


def test_short_run_writes_the_model_and_scores(tmp_path):
    script = load_script()
    script.main(
        [
            "--scenario",
            "easy",
            "--timesteps",
            "64",
            "--n-steps",
            "64",
            "--batch-size",
            "32",
            "--eval-every",
            "32",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert (tmp_path / "model.zip").is_file()
    with (tmp_path / "eval_scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    policies = {row["policy"] for row in rows}
    assert policies == {"heuristic", "random", "maskable_ppo"}
    steps = sorted({int(row["timesteps"]) for row in rows if row["policy"] == "maskable_ppo"})
    assert steps[0] == 0 and steps[-1] == 64
    assert all(0.0 <= float(row["final_score"]) <= 1.0 for row in rows)
    assert (tmp_path / "summary.csv").is_file()
