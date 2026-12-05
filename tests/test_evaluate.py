"""Tests for scripts/evaluate.py (plan #85)."""

import csv
import importlib.util
import json
import statistics
from pathlib import Path

import pytest

from apm_env.graders import SCORING_VERSION
from apm_env.policies import RandomPolicy, run_episode
from apm_env.tasks.splits import split_seeds

REPO_ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("evaluate", REPO_ROOT / "scripts" / "evaluate.py")
assert _spec and _spec.loader
evaluate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evaluate)


@pytest.fixture
def small_run(tmp_path, capsys):
    argv = ["--policies", "heuristic", "random", "--scenarios", "easy", "hard", "--seeds", "3"]
    assert evaluate.main([*argv, "--output-dir", str(tmp_path)]) == 0
    payload = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    with (tmp_path / "results.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return payload, rows, capsys.readouterr().out


def test_deterministic_policies_run_once_and_stochastic_ones_per_seed(small_run):
    payload, _, _ = small_run
    episodes = payload["episodes"]
    heuristic = [ep for ep in episodes if ep["policy"] == "heuristic"]
    random_eps = [ep for ep in episodes if ep["policy"] == "random"]
    assert [(ep["task_id"], ep["seed"]) for ep in heuristic] == [("easy", None), ("hard", None)]
    assert [(ep["task_id"], ep["seed"]) for ep in random_eps] == [
        (task, seed) for task in ("easy", "hard") for seed in range(3)
    ]


def test_summary_aggregates_the_episodes(small_run):
    payload, _, _ = small_run
    summary = {(row["policy"], row["scenario"]): row for row in payload["summary"]}
    assert set(summary) == {(p, s) for p in ("heuristic", "random") for s in ("easy", "hard")}

    for (policy, scenario), row in summary.items():
        group = [
            ep for ep in payload["episodes"] if ep["policy"] == policy and ep["task_id"] == scenario
        ]
        scores = [ep["final_score"] for ep in group]
        lengths = [ep["steps"] for ep in group]
        assert row["episodes"] == len(group)
        assert row["score_mean"] == pytest.approx(statistics.fmean(scores))
        assert row["score_min"] == min(scores) and row["score_max"] == max(scores)
        assert row["length_mean"] == pytest.approx(statistics.fmean(lengths))
        expected_std = statistics.stdev(scores) if len(scores) > 1 else 0.0
        assert row["score_std"] == pytest.approx(expected_std)

    assert summary[("heuristic", "easy")]["seeds"] == "deterministic"
    assert summary[("random", "hard")]["seeds"] == "0-2"
    assert summary[("random", "hard")]["score_std"] > 0  # the seeds do differ


def test_episodes_match_a_direct_rollout(small_run):
    payload, _, _ = small_run
    ep = next(e for e in payload["episodes"] if e["policy"] == "random" and e["seed"] == 2)
    direct = run_episode(RandomPolicy(), ep["task_id"], seed=2)
    assert ep["final_score"] == direct.final_score
    assert ep["steps"] == direct.steps


def test_csv_holds_the_summary(small_run):
    payload, rows, _ = small_run
    assert [list(r) for r in rows][0] == list(evaluate.SUMMARY_FIELDS)
    assert len(rows) == len(payload["summary"])
    for row, summary in zip(rows, payload["summary"]):
        assert row["policy"] == summary["policy"] and row["scenario"] == summary["scenario"]
        assert float(row["score_mean"]) == pytest.approx(summary["score_mean"])


def test_meta_records_the_versions(small_run):
    payload, _, out = small_run
    assert payload["meta"]["scoring_version"] == SCORING_VERSION
    assert payload["meta"]["seeds"] == 3
    assert "package_version" in payload["meta"]
    # The printed table has a row per (policy, scenario).
    assert len([line for line in out.splitlines() if line.startswith(("heuristic", "random"))]) == 4


def test_rejects_unknown_policies_and_bad_seed_counts(tmp_path):
    with pytest.raises(SystemExit):
        evaluate.main(["--policies", "greedy", "--output-dir", str(tmp_path)])
    with pytest.raises(SystemExit):
        evaluate.main(["--seeds", "0", "--output-dir", str(tmp_path)])
    assert not (tmp_path / "results.json").exists()


def _split_run(tmp_path, split, *extra):
    argv = ["--policies", "heuristic", "random", "--split", split, "--n", "3", *extra]
    assert evaluate.main([*argv, "--output-dir", str(tmp_path)]) == 0
    return json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))


def test_split_plays_the_first_seeds_of_the_split_on_generated_scenarios(tmp_path):
    payload = _split_run(tmp_path, "test")
    expected = split_seeds("test", 3)
    assert payload["meta"]["split"] == "test"
    assert payload["meta"]["scenario_seeds"] == expected
    assert payload["meta"]["scenarios"] == list(evaluate.GENERATED_SCENARIOS)
    for policy in ("heuristic", "random"):
        for scenario in evaluate.GENERATED_SCENARIOS:
            eps = [
                ep
                for ep in payload["episodes"]
                if ep["policy"] == policy and ep["task_id"] == scenario
            ]
            assert [ep["scenario_seed"] for ep in eps] == expected
            # A stochastic policy is seeded with the project's seed
            assert [ep["seed"] for ep in eps] == ([None] * 3 if policy == "heuristic" else expected)
    row = next(r for r in payload["summary"] if r["policy"] == "heuristic")
    assert row["scenario_seeds"] == f"{expected[0]}-{expected[-1]}"


def test_split_episodes_match_a_direct_rollout(tmp_path):
    payload = _split_run(tmp_path, "train", "--scenarios", "generated_hard")
    ep = next(e for e in payload["episodes"] if e["policy"] == "random")
    direct = run_episode(
        RandomPolicy(), "generated_hard", seed=ep["seed"], scenario_seed=ep["scenario_seed"]
    )
    assert ep["final_score"] == direct.final_score


def test_train_and_test_splits_play_different_projects(tmp_path):
    train = _split_run(tmp_path / "train", "train")
    test = _split_run(tmp_path / "test", "test")
    train_seeds = {ep["scenario_seed"] for ep in train["episodes"]}
    test_seeds = {ep["scenario_seed"] for ep in test["episodes"]}
    assert train_seeds and test_seeds and not train_seeds & test_seeds


def test_split_rejects_fixed_scenarios_and_bad_counts(tmp_path):
    with pytest.raises(SystemExit):
        evaluate.main(["--split", "test", "--scenarios", "easy", "--output-dir", str(tmp_path)])
    with pytest.raises(SystemExit):
        evaluate.main(["--split", "test", "--n", "0", "--output-dir", str(tmp_path)])
    with pytest.raises(SystemExit):
        evaluate.main(["--split", "validation", "--output-dir", str(tmp_path)])
    assert not (tmp_path / "results.json").exists()
