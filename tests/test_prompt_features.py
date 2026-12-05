"""Optional user-prompt sections and the prompt ablation harness (plan #89).

No real endpoint is called: inference runs against stub clients.
"""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List

import pytest

import inference
from apm_env.models import ProjectAction, TaskState
from inference import PromptOptions
from scripts import llm_eval, prompt_ablation

NOOP = llm_eval.NOOP_REPLY


def _task(task_id: str, effort: float, deps=(), status="todo", **kwargs: Any) -> TaskState:
    return TaskState(
        id=task_id,
        required_skill="backend",
        original_effort=effort,
        remaining_effort=effort if status != "done" else 0.0,
        dependencies=list(deps),
        status=status,
        **kwargs,
    )


# A small graph: a -> b -> d, a -> c -> d, with b and c mutually exclusive
# (finishing either clears both), and an unrelated leaf e.
TASKS = [
    _task("a", 2.0, is_critical_path=True),
    _task("b", 6.0, ["a"], mutually_exclusive_with="c", is_critical_path=True),
    _task("c", 1.0, ["a"], mutually_exclusive_with="b", is_critical_path=True),
    _task("d", 3.0, ["b", "c"], is_critical_path=True),
    _task("e", 1.5),
    _task("z", 4.0, status="done"),
]


def test_prompt_options_from_feature_names():
    assert PromptOptions.from_features([]) == PromptOptions()
    assert PromptOptions().name == "baseline"
    options = PromptOptions.from_features(["events", "critical_path"])
    assert options.features == ["critical_path", "events"]
    assert options.name == "critical_path+events"
    assert PromptOptions.from_features(["all"]).features == list(inference.PROMPT_FEATURES)
    with pytest.raises(ValueError, match="unknown prompt feature"):
        PromptOptions.from_features(["vibes"])


def test_the_dependency_graph_lists_what_each_open_task_unblocks():
    section = inference.dependency_graph_section(TASKS)
    lines = section.splitlines()
    assert lines[0].startswith("DEPENDENCY GRAPH")
    # Sorted by how much waits downstream: a (b, c, d) first
    assert lines[1] == "  a unblocks b, c; 3 task(s) and 10.0 effort downstream"
    assert "  b unblocks d; 1 task(s) and 3.0 effort downstream" in lines
    assert not any(line.lstrip().startswith(("d ", "e ", "z ")) for line in lines)


def test_the_critical_path_takes_the_quicker_exclusive_alternative():
    section = inference.critical_path_section(TASKS, days_remaining=5)
    assert "Longest remaining chain: a -> c -> d = 6.0 effort-days" in section
    assert "5 day(s) left (short by 1.0)" in section
    assert "Open critical-path tasks: 4 (12.0 effort remaining)" in section


def test_the_critical_path_with_no_open_tasks():
    assert "(no open tasks)" in inference.critical_path_section(TASKS[-1:], 3)


def test_the_events_section_shows_the_last_days():
    history = [(d, f"m{d}") for d in range(6)]
    section = inference.events_section(history)
    assert section.splitlines()[1:] == ["  day 3: m3", "  day 4: m4", "  day 5: m5"]


def test_the_reward_section_needs_a_previous_step(easy_env):
    obs = easy_env._create_observation()
    assert inference.reward_breakdown_section(obs) == ""
    obs = easy_env.step(ProjectAction())
    section = inference.reward_breakdown_section(obs)
    assert section.startswith("YESTERDAY'S REWARD: ")
    assert "time_cost -0.25" in section and "completion" not in section


def test_the_baseline_prompt_has_no_optional_sections(easy_env):
    obs = easy_env._create_observation()
    assert inference.build_prompt_extras(obs, PromptOptions()) == ""
    every = inference.build_prompt_extras(obs, PromptOptions.from_features(["all"]))
    for header in ("DEPENDENCY GRAPH", "CRITICAL PATH", "EVENTS OF THE LAST"):
        assert header in every
    assert "YESTERDAY'S REWARD" not in every  # nothing to report right after reset


class StubClient:
    def __init__(self, reply: str = NOOP) -> None:
        self.calls: List[dict] = []
        self.reply = reply
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.reply))]
        )


def _user_prompts(client: StubClient) -> List[str]:
    return [call["messages"][1]["content"] for call in client.calls]


def test_run_task_adds_the_chosen_sections(capsys, tmp_path):
    client = StubClient()
    options = PromptOptions.from_features(["events", "reward_breakdown"])
    result = asyncio.run(
        inference.run_task(
            client,
            inference.InProcessEnvClient(),
            "easy",
            prompt_options=options,
            trajectory_dir=tmp_path,
        )
    )
    prompts = _user_prompts(client)
    assert result.error is None and len(prompts) == result.stats.steps > 3
    assert "YESTERDAY'S REWARD" not in prompts[0] and "YESTERDAY'S REWARD" in prompts[1]
    assert "  day 0: Project" in prompts[2] and "  day 0: Project" not in prompts[3]
    assert all("DEPENDENCY GRAPH" not in p for p in prompts)
    # The variant is part of the trajectory's policy and file name
    (path,) = tmp_path.iterdir()
    assert "events-reward_breakdown" in path.name
    start = json.loads(path.read_text().splitlines()[0])
    assert start["policy"].endswith(":events+reward_breakdown")
    # The return is the sum of the rewards logged on the [STEP] lines
    assert result.episode_return == pytest.approx(
        sum(
            float(line.rsplit("reward=", 1)[1])
            for line in capsys.readouterr().out.splitlines()
            if line.startswith("[STEP]")
        ),
        abs=0.01 * result.stats.steps,
    )


def test_the_baseline_prompt_is_unchanged_by_default():
    client = StubClient()
    asyncio.run(inference.run_task(client, inference.InProcessEnvClient(), "easy", max_steps=2))
    for prompt in _user_prompts(client):
        assert "DEPENDENCY GRAPH" not in prompt and "CRITICAL PATH" not in prompt
        assert prompt.startswith("=== Day ") and prompt.endswith("Reply with JSON only.")
        # No stray indentation from the template
        assert all(not line.startswith("      ") for line in prompt.splitlines())


def test_the_command_line_selects_prompt_features():
    assert inference.parse_args([]).prompt_features == []
    args = inference.parse_args(["--prompt-features", "critical_path", "events"])
    assert PromptOptions.from_features(args.prompt_features).name == "critical_path+events"
    with pytest.raises(SystemExit):
        inference.parse_args(["--prompt-features", "vibes"])


def test_the_in_process_client_plays_an_episode():
    env = inference.InProcessEnvClient()
    result = asyncio.run(env.reset(task_id="easy"))
    assert result.observation.day == 0 and not result.done
    result = asyncio.run(env.step(ProjectAction()))
    assert result.observation.day == 1 and result.reward == result.observation.reward
    assert env.get_project_state().day == 1
    asyncio.run(env.close())


# ---------------------------------------------------------------------------
# The harness and scripts/prompt_ablation.py
# ---------------------------------------------------------------------------


def test_run_llm_episodes_counts_fallbacks_and_prompt_size():
    replies = iter(["nonsense"] + [NOOP] * 100)
    client = StubClient()
    client.chat.completions.create = lambda **kw: SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=next(replies)))]
    )
    (episode,) = llm_eval.run_llm_episodes(client, "x", ["easy"])
    assert episode.label == "x" and episode.scenario == "easy" and episode.error is None
    assert episode.parse_errors == episode.fallbacks == 1
    assert episode.llm_actions == episode.steps - 1
    assert episode.prompt_chars_mean > len(inference.SYSTEM_PROMPT)


def test_repeats_and_summary():
    episodes = llm_eval.run_llm_episodes(llm_eval.DryRunClient(), "dry", ["easy"], repeats=2)
    assert [ep.repeat for ep in episodes] == [0, 1]
    (row,) = llm_eval.summarize(episodes)
    assert row["episodes"] == 2 and row["score_std"] == 0.0  # no-op replies: same episode
    assert set(row) == set(llm_eval.SUMMARY_FIELDS)


def test_prompt_ablation_dry_run(tmp_path: Path, capsys):
    out = tmp_path / "abl"
    argv = ["--dry-run", "--scenarios", "easy", "--output-dir", str(out)]
    argv += ["--variants", "baseline", "critical_path+events", "all"]
    assert prompt_ablation.main(argv) == 0
    payload = json.loads((out / "results.json").read_text())
    assert payload["meta"]["dry_run"] is True and payload["meta"]["model"] == "dry-run"
    assert payload["meta"]["scoring_version"]
    assert [row["label"] for row in payload["summary"]] == [
        "baseline",
        "critical_path+events",
        "all",
    ]
    by_label = {row["label"]: row for row in payload["summary"]}
    # More sections, longer prompts; the same no-op replies, the same score
    assert by_label["baseline"]["prompt_chars_mean"] < by_label["all"]["prompt_chars_mean"]
    assert by_label["baseline"]["score_mean"] == by_label["all"]["score_mean"]
    assert (out / "results.csv").read_text().startswith("label,scenario,episodes,")
    printed = capsys.readouterr().out
    assert "vs base" in printed and "DRY RUN" in printed


def test_prompt_ablation_rejects_bad_variants_and_a_missing_key(monkeypatch, tmp_path):
    with pytest.raises(SystemExit):
        prompt_ablation.main(["--dry-run", "--variants", "vibes"])
    monkeypatch.setattr(inference, "API_KEY", None)
    with pytest.raises(SystemExit):
        prompt_ablation.main(["--output-dir", str(tmp_path)])
