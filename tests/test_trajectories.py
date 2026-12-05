"""Tests for JSONL trajectory logging (plan #86)."""

import asyncio
import importlib.util
import json
from pathlib import Path

import pytest

import inference
from apm_env.models import ProjectAction, ProjectObservation
from apm_env.policies import HeuristicPolicy, RandomPolicy, run_episode
from apm_env.server.environment import AdaptiveProjectManagerEnv
from apm_env.trajectories import (
    SCHEMA_VERSION,
    TrajectoryWriter,
    compact_observation,
    read_trajectory,
    trajectory_filename,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
TASK_IDS = ("easy", "medium", "hard")
# Left out of the compact observation (stored on the step record instead).
NOT_IN_OBSERVATION = {
    "metadata",
    "reward",
    "raw_reward",
    "reward_breakdown",
    "done",
    "final_score",
    "scoring_version",
}


def _record_episode(policy, task_id, path, seed=None):
    """Play an episode by hand, keeping every observation and action, and log it."""
    env = AdaptiveProjectManagerEnv()
    obs = env.reset(task_id=task_id)
    policy.reset(seed)
    observations, actions = [obs], []
    with TrajectoryWriter(path) as writer:
        writer.start(task_id, policy=policy.name, seed=seed, observation=obs)
        while not obs.done:
            action = policy.act(obs)
            result = env.step(action)
            writer.step(obs, action, result)
            observations.append(result)
            actions.append(action)
            obs = result
        writer.end(obs, obs.final_score)
    return observations, actions


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_round_trip(tmp_path, task_id):
    path = tmp_path / "episode.jsonl"
    observations, actions = _record_episode(RandomPolicy(), task_id, path, seed=5)
    records = read_trajectory(path)

    start, steps, end = records[0], records[1:-1], records[-1]
    assert [r["type"] for r in records] == ["start"] + ["step"] * len(actions) + ["end"]
    assert start["schema_version"] == SCHEMA_VERSION
    assert (start["task_id"], start["policy"], start["seed"]) == (task_id, "random", 5)
    assert start["scoring_version"] == observations[0].scoring_version

    for i, record in enumerate(steps):
        before, after = observations[i], observations[i + 1]
        assert record["step"] == i + 1
        # The observation the action was chosen from, and the action, read back
        restored = ProjectObservation.model_validate(record["observation"])
        assert restored.model_dump(exclude=NOT_IN_OBSERVATION) == before.model_dump(
            exclude=NOT_IN_OBSERVATION
        )
        assert ProjectAction.model_validate(record["action"]) == actions[i]
        assert record["reward"] == after.reward
        assert record["raw_reward"] == after.raw_reward
        assert record["reward_breakdown"] == after.reward_breakdown
        assert sum(record["reward_breakdown"].values()) == pytest.approx(record["raw_reward"])
        assert record["done"] == after.done

    final = observations[-1]
    assert end["steps"] == len(actions)
    assert end["final_score"] == final.final_score
    assert end["episode_return"] == pytest.approx(sum(o.reward for o in observations[1:]))
    restored = ProjectObservation.model_validate(end["observation"])
    assert restored.model_dump(exclude=NOT_IN_OBSERVATION) == final.model_dump(
        exclude=NOT_IN_OBSERVATION
    )


def test_run_episode_writes_the_same_trajectory(tmp_path):
    _record_episode(HeuristicPolicy(), "medium", tmp_path / "manual.jsonl")
    with TrajectoryWriter(tmp_path / "rollout.jsonl") as writer:
        outcome = run_episode(HeuristicPolicy(), "medium", trajectory=writer)
    assert read_trajectory(tmp_path / "rollout.jsonl") == read_trajectory(tmp_path / "manual.jsonl")
    end = read_trajectory(tmp_path / "rollout.jsonl")[-1]
    assert end["final_score"] == outcome.final_score
    assert end["episode_return"] == pytest.approx(outcome.episode_return)


def test_compact_observation_leaves_out_metadata_and_reward_fields(easy_env):
    obs = easy_env.step(HeuristicPolicy().act(easy_env.reset()))
    compact = compact_observation(obs)
    assert not NOT_IN_OBSERVATION & set(compact)
    assert len(json.dumps(compact)) < len(obs.model_dump_json())
    # A single line of JSON per record
    assert "\n" not in json.dumps(compact, separators=(",", ":"))


def test_trajectory_filenames_are_safe():
    assert trajectory_filename("random", "easy", 3) == "random_easy_3.jsonl"
    assert trajectory_filename("heuristic", "easy", None) == "heuristic_easy.jsonl"
    assert (
        trajectory_filename("llm", "Qwen/Qwen2.5-72B Instruct", "hard")
        == "llm_Qwen-Qwen2.5-72B-Instruct_hard.jsonl"
    )


def test_evaluate_writes_a_trajectory_per_episode(tmp_path):
    spec = importlib.util.spec_from_file_location("evaluate", REPO_ROOT / "scripts" / "evaluate.py")
    assert spec and spec.loader
    evaluate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluate)

    trajectories = tmp_path / "traj"
    argv = ["--policies", "heuristic", "random", "--scenarios", "easy", "--seeds", "2"]
    assert (
        evaluate.main([*argv, "--output-dir", str(tmp_path), "--trajectories", str(trajectories)])
        == 0
    )
    files = sorted(p.name for p in trajectories.iterdir())
    assert files == ["heuristic_easy.jsonl", "random_easy_0.jsonl", "random_easy_1.jsonl"]

    results = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    for episode in results["episodes"]:
        name = trajectory_filename(episode["policy"], episode["task_id"], episode["seed"])
        end = read_trajectory(trajectories / name)[-1]
        assert end["final_score"] == episode["final_score"]
        assert end["steps"] == episode["steps"]


def test_inference_writes_a_trajectory_with_fallback_info(tmp_path, capsys):
    from tests.test_inference import VALID_REPLY, InProcessEnv, StubClient

    client = StubClient(lambda n: RuntimeError("down") if n == 2 else VALID_REPLY)
    result = asyncio.run(
        inference.run_task(client, InProcessEnv(), "easy", trajectory_dir=tmp_path)
    )
    capsys.readouterr()
    (path,) = tmp_path.iterdir()
    assert path.name == trajectory_filename("llm", inference.MODEL_NAME, "easy")

    records = read_trajectory(path)
    assert records[0]["policy"] == f"llm:{inference.MODEL_NAME}"
    steps = [r for r in records if r["type"] == "step"]
    assert [r["info"]["fallback"] for r in steps[:3]] == [False, True, False]
    assert sum(r["info"]["fallback"] for r in steps) == result.stats.fallbacks == 1
    assert records[-1]["type"] == "end"
    assert records[-1]["final_score"] == result.score


def test_a_failed_inference_episode_has_no_end_record(tmp_path, capsys):
    from tests.test_inference import InProcessEnv, StubClient

    client = StubClient(lambda n: "not json")
    result = asyncio.run(
        inference.run_task(
            client, InProcessEnv(), "easy", allow_fallback=False, trajectory_dir=tmp_path
        )
    )
    capsys.readouterr()
    assert result.error is not None
    (path,) = tmp_path.iterdir()
    assert [r["type"] for r in read_trajectory(path)] == ["start"]
