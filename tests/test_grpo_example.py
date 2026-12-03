"""examples/grpo_train.py (plan #117): the reward function, with stub generators.

No model is downloaded and TRL is not needed: only the dependency-free part
of the example is tested.
"""

import importlib.util
import json
from pathlib import Path

import pytest

from apm_env.models import ProjectAction
from apm_env.policies import HeuristicPolicy, IdlePolicy, run_episode
from apm_env.server.environment import AdaptiveProjectManagerEnv
from apm_env.tasks.splits import TRAIN_SEEDS
from inference import build_system_prompt

SCRIPT = Path(__file__).resolve().parent.parent / "examples" / "grpo_train.py"


@pytest.fixture(scope="module")
def grpo():
    spec = importlib.util.spec_from_file_location("grpo_train", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def as_json(action: ProjectAction) -> str:
    return json.dumps(action.model_dump(exclude={"metadata"}))


def heuristic_reply(task_id: str = "easy") -> str:
    env = AdaptiveProjectManagerEnv()
    obs = env.reset(task_id=task_id)
    return as_json(HeuristicPolicy().act(obs))


def test_heuristic_action_then_heuristic_scores_like_the_heuristic(grpo):
    reward = grpo.EpisodeReward()
    expected = run_episode(HeuristicPolicy(), "easy").final_score
    assert reward.score(heuristic_reply(), "easy", None, 0) == pytest.approx(expected)
    assert reward.stats == {"invalid": 0, "fallbacks": 0, "episodes": 1}


def test_invalid_reply_gets_the_invalid_reward(grpo):
    reward = grpo.EpisodeReward(invalid_reward=-0.5)
    assert reward.score("I would assign Alice.", "easy", None, 0) == -0.5
    assert reward.stats["invalid"] == 1 and reward.stats["episodes"] == 0


def test_a_worse_action_scores_lower(grpo):
    reward = grpo.EpisodeReward()
    good = reward.score(heuristic_reply(), "easy", None, 0)
    # Doing nothing on day 1, then the heuristic
    idle = reward.score('{"assignments": []}', "easy", None, 0)
    assert 0.0 <= idle < good <= 1.0


def test_stub_generator_plays_the_remaining_days(grpo):
    calls = []

    def idle_generator(system: str, user: str) -> str:
        calls.append((system, user))
        return '{"assignments": [], "contingency_action": "none"}'

    reward = grpo.EpisodeReward(generator=idle_generator)
    score = reward.score('{"assignments": []}', "easy", None, 0)
    # The generator answered every day after the first: an idle episode
    expected = run_episode(IdlePolicy(), "easy")
    assert score == pytest.approx(expected.final_score)
    assert len(calls) == expected.steps - 1
    env = AdaptiveProjectManagerEnv()
    env.reset(task_id="easy")
    assert calls[0][0] == build_system_prompt(env)
    assert "Day 1" in calls[0][1] or "day 1" in calls[0][1].lower()


def test_generator_is_capped_and_falls_back(grpo):
    calls = []

    def broken_generator(system: str, user: str) -> str:
        calls.append(user)
        return "not json"

    reward = grpo.EpisodeReward(generator=broken_generator, max_generated_days=3)
    score = reward.score(heuristic_reply(), "easy", None, 0)
    assert len(calls) == 3
    assert reward.stats["fallbacks"] == 3
    # Every generated day fell back to the heuristic: the heuristic's episode
    assert score == pytest.approx(run_episode(HeuristicPolicy(), "easy").final_score)


def test_trl_call_convention(grpo):
    reward = grpo.EpisodeReward()
    rows = grpo.build_dataset(["easy"], days=[0, 2])
    completions = [
        [{"role": "assistant", "content": heuristic_reply()}],
        [{"role": "assistant", "content": "{}"}],
    ]
    scores = reward(
        prompts=[r["prompt"] for r in rows],
        completions=completions,
        task_id=[r["task_id"] for r in rows],
        scenario_seed=[r["scenario_seed"] for r in rows],
        start_day=[r["start_day"] for r in rows],
        trainer_state=None,
    )
    assert len(scores) == 2 and all(0.0 <= s <= 1.0 for s in scores)
    assert reward.__name__ == "episode_score"


def test_build_dataset_rows(grpo):
    rows = grpo.build_dataset(["easy", "generated_easy"], projects=2, days=[0, 3])
    fixed = [r for r in rows if r["task_id"] == "easy"]
    generated = [r for r in rows if r["task_id"] == "generated_easy"]
    assert [r["start_day"] for r in fixed] == [0, 3]
    assert {r["scenario_seed"] for r in fixed} == {None}
    assert len(generated) == 4 and all(r["scenario_seed"] in TRAIN_SEEDS for r in generated)
    system, user = (m["content"] for m in fixed[1]["prompt"])
    assert [m["role"] for m in fixed[1]["prompt"]] == ["system", "user"]
    assert "JSON" in system and user


def test_dataset_day_replays_the_same_state(grpo):
    """The reward replays the dataset's prefix, so it scores the state the prompt showed."""
    (row,) = grpo.build_dataset(["medium"], days=[4])
    env, obs = grpo.reset_env("medium", None)
    obs = grpo.advance(env, obs, row["start_day"])
    assert grpo.prompts(env, obs)[1] == row["prompt"][1]["content"]


def test_parse_args_defaults(grpo):
    args = grpo.parse_args([])
    assert args.scenario == ["easy"] and args.model == grpo.DEFAULT_MODEL
    with pytest.raises(SystemExit):
        grpo.parse_args(["--scenario", "nope"])


def test_grpo_config_builds(grpo, tmp_path):
    """The trainer's settings are valid for the installed TRL (no model is loaded)."""
    pytest.importorskip("trl")
    args = grpo.parse_args(["--output-dir", str(tmp_path), "--max-steps", "1"])
    config = grpo.make_config(args)
    assert config.num_generations == args.num_generations
    assert config.max_completion_length == args.max_completion_length
