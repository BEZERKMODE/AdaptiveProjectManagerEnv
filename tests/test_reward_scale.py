"""Tests for the step-reward scaling and the reported raw reward (plan #42)."""

import pytest

from apm_env.client import AdaptiveProjectManagerClient
from apm_env.models import Assignment, ProjectAction
from apm_env.server.environment import AdaptiveProjectManagerEnv
from apm_env.tasks import SHIPPED_SCENARIOS
from inference import get_heuristic_action

TASK_IDS = SHIPPED_SCENARIOS


def _task(env, task_id):
    return next(t for t in env.get_project_state().tasks if t.id == task_id)


def test_reward_is_the_scaled_raw_reward(easy_env):
    obs = easy_env.step(
        ProjectAction(assignments=[Assignment(employee_id="emp_1", task_id="task_1")])
    )

    assert obs.raw_reward == pytest.approx(0.25)  # +0.5 skill match - 0.25 time cost
    assert obs.metadata["raw_reward"] == obs.raw_reward
    assert obs.reward == pytest.approx(obs.raw_reward / easy_env.REWARD_NORMALIZE_FACTOR)


def test_reset_observation_has_zero_raw_reward(easy_env):
    obs = easy_env.reset(task_id="easy")
    assert obs.raw_reward == 0.0


def test_big_unblocking_completion_is_not_clipped(hard_env):
    # task_1 unblocks 12 downstream tasks: 5 + 2 + 1.5 * 12 + 0.5 - 0.25 = 25.25.
    # Under the old /10 scaling this saturated at 1.0, same as a 10-point step.
    _task(hard_env, "task_1").remaining_effort = 0.1

    obs = hard_env.step(
        ProjectAction(assignments=[Assignment(employee_id="emp_2", task_id="task_1")])
    )

    assert _task(hard_env, "task_1").status == "done"
    assert obs.raw_reward == pytest.approx(25.25)
    assert obs.reward == pytest.approx(25.25 / 40)
    assert obs.reward < 1.0


@pytest.mark.parametrize("raw, scaled", [(1000.0, 1.0), (-1000.0, -1.0), (0.0, 0.0)])
def test_scaled_reward_stays_bounded(raw, scaled):
    assert AdaptiveProjectManagerEnv()._scale_reward(raw) == scaled


@pytest.mark.parametrize(
    "dense, terminal, scaled",
    [
        (4.0, 400.0, 0.1 + 10.0),  # neither part clipped
        (1000.0, 400.0, 1.0 + 10.0),  # only the dense part is clipped
        (-1000.0, 800.0, -1.0 + 20.0),
        (0.0, 0.0, 0.0),
    ],
)
def test_the_terminal_reward_is_scaled_but_not_clipped(dense, terminal, scaled):
    env = AdaptiveProjectManagerEnv()
    assert env._scale_reward(dense + terminal, terminal=terminal) == pytest.approx(scaled)


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_heuristic_rollouts_never_reach_the_clip(task_id):
    """The dense part (raw_reward without terminal_score) stays inside the clip."""
    env = AdaptiveProjectManagerEnv()
    obs = env.reset(task_id=task_id)
    while not obs.done:
        obs = env.step(
            get_heuristic_action(
                tasks=obs.tasks,
                employees=obs.employees,
                day=obs.day,
                days_remaining=obs.days_remaining,
                average_burnout=obs.average_burnout,
            )
        )
        terminal = obs.reward_breakdown["terminal_score"]
        assert abs(obs.raw_reward - terminal) < env.REWARD_NORMALIZE_FACTOR
        assert obs.reward == pytest.approx(obs.raw_reward / env.REWARD_NORMALIZE_FACTOR)


def test_raw_reward_survives_http_serialization(easy_env):
    from openenv.core.env_server.serialization import serialize_observation

    obs = easy_env.step(
        ProjectAction(assignments=[Assignment(employee_id="emp_1", task_id="task_1")])
    )
    client = AdaptiveProjectManagerClient.__new__(AdaptiveProjectManagerClient)
    parsed = client._parse_result(serialize_observation(obs)).observation

    assert parsed.raw_reward == pytest.approx(obs.raw_reward)
    assert parsed.reward == pytest.approx(obs.reward)


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_the_return_follows_the_final_score(task_id):
    """
    The terminal reward makes the episode return rank episodes like the
    grader: across the heuristic, idle and 30 random-policy episodes, any
    episode that scores 0.1 more than another also earns a higher return.
    """
    from apm_env.policies import HeuristicPolicy, IdlePolicy, RandomPolicy, run_episode

    episodes = [run_episode(HeuristicPolicy(), task_id), run_episode(IdlePolicy(), task_id)]
    episodes += [run_episode(RandomPolicy(), task_id, seed) for seed in range(30)]
    for better in episodes:
        for worse in episodes:
            if better.final_score >= worse.final_score + 0.1:
                assert better.episode_return > worse.episode_return
