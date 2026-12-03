"""Tests for scripts/benchmark.py, the multi-model benchmark and leaderboard (plan #91).

No endpoint is called: models run with --dry-run (no-op replies).
"""

import json
from pathlib import Path

import pytest

from apm_env.graders import SCORING_VERSION
from scripts import benchmark

REPO_ROOT = Path(__file__).resolve().parent.parent

CONFIG = """
defaults:
  api_key_env: BENCH_TEST_KEY
models:
  - name: model-a
    model: org/model-a
  - model: org/model-b
    prompt_features: [critical_path]
    repeats: 2
"""


@pytest.fixture
def config(tmp_path: Path) -> Path:
    path = tmp_path / "bench.yaml"
    path.write_text(CONFIG, encoding="utf-8")
    return path


def _run(tmp_path: Path, *argv: str) -> dict:
    out = tmp_path / "out"
    board = tmp_path / "board" / "LEADERBOARD.md"
    args = [*argv, "--scenarios", "easy", "--seeds", "2", "--output-dir", str(out)]
    assert benchmark.main([*args, "--leaderboard", str(board)]) == 0
    return json.loads((board.with_name("leaderboard.json")).read_text(encoding="utf-8"))


def test_the_example_config_is_valid():
    models = benchmark.load_config(REPO_ROOT / "scripts" / "benchmark.example.yaml")
    assert models and all(m["model"] and m["name"] for m in models)


def test_load_config_fills_in_defaults(config):
    a, b = benchmark.load_config(config)
    assert (a["name"], a["api_key_env"], a["temperature"]) == ("model-a", "BENCH_TEST_KEY", 0.0)
    assert (b["name"], b["prompt_features"], b["repeats"]) == ("org/model-b", ["critical_path"], 2)


@pytest.mark.parametrize(
    "text, message",
    [
        ("models: [{name: x}]", "needs a 'model'"),
        ("models: [{model: x, colour: red}]", "unknown key"),
        ("models: [{model: x, prompt_features: [vibes]}]", "unknown prompt feature"),
        ("models: [{model: x, response_format: xml}]", "response_format"),
        ("models: [{model: x}, {model: x}]", "unique"),
        ("defaults: {colour: red}", "unknown default"),
        ("- a list", "mapping"),
    ],
)
def test_load_config_rejects_mistakes(tmp_path, text, message):
    path = tmp_path / "bad.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(benchmark.ConfigError, match=message):
        benchmark.load_config(path)


def test_a_dry_run_benchmarks_every_model_and_the_baselines(tmp_path, config, capsys):
    data = _run(tmp_path, "--config", str(config), "--dry-run")
    rows = {row["label"]: row for row in data["rows"]}
    assert set(rows) == {
        "model-a (dry run)",
        "org/model-b (dry run)",
        "heuristic",
        "random",
        "idle",
    }
    assert data["scoring_version"] == SCORING_VERSION
    assert all(row["scoring_version"] == SCORING_VERSION for row in rows.values())
    # No-op replies play like the idle policy
    assert rows["model-a (dry run)"]["scores"]["easy"]["mean"] == pytest.approx(
        rows["idle"]["scores"]["easy"]["mean"]
    )
    assert rows["org/model-b (dry run)"]["scores"]["easy"]["episodes"] == 2
    assert rows["random"]["scores"]["easy"]["episodes"] == 2  # --seeds 2
    assert rows["model-a (dry run)"]["fallbacks"] == 0

    board = (tmp_path / "board" / "LEADERBOARD.md").read_text(encoding="utf-8")
    assert "| Rank | Agent | Type | Easy | Mean | Fallbacks | SCORING_VERSION | Date |" in board
    assert "| 1 | heuristic | baseline |" in board
    assert "0 / 12 steps (0%)" in board  # easy: 12 days
    assert "No LLM has been benchmarked" not in board
    results = json.loads((tmp_path / "out" / "results.json").read_text(encoding="utf-8"))
    assert results["meta"]["dry_run"] is True and len(results["episodes"]) == 3


def test_baselines_only_needs_no_config_or_key(tmp_path, monkeypatch):
    monkeypatch.delenv("BENCH_TEST_KEY", raising=False)
    data = _run(tmp_path, "--baselines-only")
    assert [row["label"] for row in data["rows"]] == ["heuristic", "random", "idle"]
    board = (tmp_path / "board" / "LEADERBOARD.md").read_text(encoding="utf-8")
    assert "No LLM has been benchmarked" in board


def test_a_missing_key_stops_the_run_unless_skipped(tmp_path, config, monkeypatch):
    monkeypatch.delenv("BENCH_TEST_KEY", raising=False)
    with pytest.raises(SystemExit):
        benchmark.main(["--config", str(config), "--output-dir", str(tmp_path)])
    data = _run(tmp_path, "--config", str(config), "--skip-missing-keys", "--baselines", "idle")
    assert [row["label"] for row in data["rows"]] == ["idle"]


def test_runs_merge_by_label_and_drop_other_scoring_versions(tmp_path, capsys):
    board_dir = tmp_path / "board"
    board_dir.mkdir()
    old = [
        {"label": "idle", "kind": "baseline", "scoring_version": SCORING_VERSION, "scores": {}},
        {"label": "kept", "kind": "llm", "scoring_version": SCORING_VERSION, "scores": {}},
        {"label": "stale", "kind": "llm", "scoring_version": "0", "scores": {}},
    ]
    (board_dir / "leaderboard.json").write_text(json.dumps({"rows": old}), encoding="utf-8")
    data = _run(tmp_path, "--baselines-only", "--baselines", "idle")
    labels = [row["label"] for row in data["rows"]]
    assert labels == ["kept", "idle"]
    assert data["rows"][1]["scores"]  # the new idle row replaced the old one
    assert "dropping leaderboard row 'stale'" in capsys.readouterr().err


def test_a_dry_run_never_writes_to_docs_by_default(tmp_path, config):
    assert (
        benchmark.main(
            ["--config", str(config), "--dry-run", "--baselines", "--scenarios", "easy"]
            + ["--output-dir", str(tmp_path)]
        )
        == 0
    )
    assert (tmp_path / "LEADERBOARD.md").exists()
    assert "(dry run)" not in (REPO_ROOT / "docs" / "LEADERBOARD.md").read_text(encoding="utf-8")


def test_the_command_line_needs_a_config_or_baselines_only():
    with pytest.raises(SystemExit):
        benchmark.main([])


def test_the_committed_leaderboard_is_current():
    data = json.loads((REPO_ROOT / "docs" / "leaderboard.json").read_text(encoding="utf-8"))
    assert data["scoring_version"] == SCORING_VERSION
    rendered = benchmark.render_leaderboard(data["rows"], data["scenarios"], data.get("expert"))
    assert (REPO_ROOT / "docs" / "LEADERBOARD.md").read_text(encoding="utf-8") == rendered


def test_the_committed_baseline_rows_match_a_fresh_run():
    data = json.loads((REPO_ROOT / "docs" / "leaderboard.json").read_text(encoding="utf-8"))
    committed = {row["label"]: row for row in data["rows"] if row["kind"] == "baseline"}
    fresh = benchmark.baseline_rows(list(committed), data["scenarios"], seeds=10, date="")
    for row in fresh:
        for scenario, cell in row["scores"].items():
            expected = committed[row["label"]]["scores"][scenario]
            assert cell == pytest.approx(expected), (row["label"], scenario)


def test_the_committed_expert_table_matches_a_fresh_run():
    data = json.loads((REPO_ROOT / "docs" / "leaderboard.json").read_text(encoding="utf-8"))
    expert = data["expert"]
    assert expert["scenarios"] == ["generated_expert"]
    committed = {row["label"]: row for row in expert["rows"]}
    assert set(committed) == set(benchmark.BASELINE_POLICIES)
    fresh = benchmark.expert_block(list(committed), seeds=10, date="")
    for row in fresh["rows"]:
        for scenario, cell in row["scores"].items():
            expected = committed[row["label"]]["scores"][scenario]
            assert cell == pytest.approx(expected), (row["label"], scenario)


def test_the_expert_table_is_separate_from_the_main_table():
    data = json.loads((REPO_ROOT / "docs" / "leaderboard.json").read_text(encoding="utf-8"))
    assert "generated_expert" not in data["scenarios"]
    for row in data["rows"]:
        assert "generated_expert" not in row["scores"]
    board = (REPO_ROOT / "docs" / "LEADERBOARD.md").read_text(encoding="utf-8")
    assert "## Expert" in board
