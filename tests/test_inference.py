"""Tests for the LLM baseline script, inference.py, with a stub LLM client (plan #81+).

No real endpoint is called: StubClient stands in for openai.OpenAI and
InProcessEnv for the Docker-backed AdaptiveProjectManagerClient.
"""

import asyncio
import json
import re
from types import SimpleNamespace
from typing import Callable, List, Optional, Union

import pytest

import inference
from apm_env.graders import grade_hard
from apm_env.models import ProjectAction, ProjectObservation
from apm_env.server.environment import AdaptiveProjectManagerEnv
from inference import EpisodeStats, LLMActionError, get_model_action, run_task, run_tasks

VALID_REPLY = json.dumps({"assignments": [], "contingency_action": "none"})

# A reply is a string (the message content) or an exception to raise.
Reply = Union[str, BaseException]


class StubClient:
    """Duck-types the part of openai.OpenAI that inference.py calls."""

    def __init__(self, reply: Callable[[int], Reply]):
        self._reply = reply
        self.calls: List[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        reply = self._reply(len(self.calls))
        if isinstance(reply, BaseException):
            raise reply
        message = SimpleNamespace(content=reply)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class InProcessEnv:
    """The async reset/step interface of the client, over an in-process environment."""

    def __init__(self) -> None:
        self.env = AdaptiveProjectManagerEnv()

    @staticmethod
    def _result(obs: ProjectObservation) -> SimpleNamespace:
        return SimpleNamespace(observation=obs, reward=obs.reward, done=obs.done)

    async def reset(self, task_id: str) -> SimpleNamespace:
        return self._result(self.env.reset(task_id=task_id))

    async def step(self, action: ProjectAction) -> SimpleNamespace:
        return self._result(self.env.step(action))

    def get_project_state(self):
        return self.env.get_project_state()


class RemoteLikeEnv(InProcessEnv):
    """Like the Docker/HTTP client: no access to the full project state."""

    get_project_state = None  # type: ignore[assignment]


def _model_action(client, obs: ProjectObservation, stats: Optional[EpisodeStats], **kwargs):
    return get_model_action(
        client=client,
        day=obs.day,
        days_remaining=obs.days_remaining,
        budget_remaining=obs.budget_remaining,
        project_completion=obs.project_completion,
        average_burnout=obs.average_burnout,
        tasks=obs.tasks,
        employees=obs.employees,
        message=obs.message,
        stats=stats,
        **kwargs,
    )


def _stats_line(output: str) -> dict:
    match = re.search(r"\[STATS\] (.*)", output)
    assert match, output
    fields = dict(pair.split("=", 1) for pair in match.group(1).split())
    return {k: (v if k == "task" else int(v)) for k, v in fields.items()}


def test_a_valid_reply_is_counted_as_an_llm_action(easy_env):
    stats = EpisodeStats()
    action = _model_action(StubClient(lambda n: VALID_REPLY), easy_env.reset(), stats)
    assert action == ProjectAction()
    assert stats == EpisodeStats(llm_actions=1)
    assert stats.fallbacks == 0


@pytest.mark.parametrize(
    "reply, field",
    [
        (RuntimeError("connection refused"), "api_errors"),
        ("I think you should hire more people.", "parse_errors"),
        ('{"assignments": [], "contingency_action": "panic"}', "parse_errors"),
        ('{"assignments": [{"employee_id": "emp_1"}]}', "parse_errors"),
    ],
)
def test_a_failed_reply_falls_back_to_the_heuristic_and_is_counted(easy_env, reply, field):
    obs = easy_env.reset()
    stats = EpisodeStats()
    action = _model_action(StubClient(lambda n: reply), obs, stats)
    heuristic = inference.get_heuristic_action(
        tasks=obs.tasks,
        employees=obs.employees,
        day=obs.day,
        days_remaining=obs.days_remaining,
        average_burnout=obs.average_burnout,
    )
    assert action == heuristic
    assert getattr(stats, field) == 1
    assert stats.fallbacks == 1
    assert stats.llm_actions == 0


@pytest.mark.parametrize("reply", [RuntimeError("timeout"), "not json"])
def test_no_fallback_raises_instead(easy_env, reply):
    stats = EpisodeStats()
    with pytest.raises(LLMActionError):
        _model_action(StubClient(lambda n: reply), easy_env.reset(), stats, allow_fallback=False)
    assert stats.fallbacks == 1


def test_run_task_reports_fallbacks_in_a_stats_line(capsys):
    # Every third call fails: one by raising, the next by replying nonsense.
    def reply(n: int) -> Reply:
        if n % 6 == 3:
            return RuntimeError("rate limited")
        if n % 6 == 0:
            return "sorry, I can't help with that"
        return VALID_REPLY

    client = StubClient(reply)
    asyncio.run(run_task(client, InProcessEnv(), "easy"))
    out = capsys.readouterr().out

    stats = _stats_line(out)
    calls = len(client.calls)
    assert stats["task"] == "easy"
    assert stats["steps"] == calls == len(re.findall(r"^\[STEP\]", out, re.M))
    assert stats["api_errors"] == (calls + 3) // 6
    assert stats["parse_errors"] == calls // 6
    assert stats["fallbacks"] == stats["api_errors"] + stats["parse_errors"] > 0
    assert stats["llm_actions"] == calls - stats["fallbacks"]
    # [STATS] comes before [END], which keeps its format.
    assert out.index("[STATS]") < out.index("[END]")
    assert re.search(r"^\[END\] task=easy score=[\d.]+$", out, re.M)


def test_run_task_with_no_fallback_stops_at_the_first_failure(capsys):
    client = StubClient(lambda n: VALID_REPLY if n < 3 else RuntimeError("down"))
    asyncio.run(run_task(client, InProcessEnv(), "easy", allow_fallback=False))
    out = capsys.readouterr().out
    assert len(client.calls) == 3
    stats = _stats_line(out)
    assert (stats["steps"], stats["llm_actions"], stats["api_errors"]) == (2, 2, 1)
    assert "[ERROR]" in out


def test_local_verify_accepts_a_log_with_stats_lines(capsys):
    from scripts import local_verify

    log = "\n".join(
        [
            "[START] task=easy",
            '[STEP] day=2 action={"assignments":[],"contingency":"none"} reward=0.10',
            "[STATS] task=easy steps=1 llm_actions=0 fallbacks=1 api_errors=1 parse_errors=0",
            "[END] task=easy score=0.50",
        ]
    )
    assert local_verify.test_output_parsing(log, "test")
    assert "1 step(s) were played by the heuristic fallback" in capsys.readouterr().out


def _final_score(output: str) -> float:
    match = re.search(r"^\[END\] task=\S+ score=([\d.]+)$", output, re.M)
    assert match, output
    return float(match.group(1))


def test_an_episode_cut_short_is_scored_by_the_real_grader(capsys):
    env = InProcessEnv()
    result = asyncio.run(run_task(StubClient(lambda n: VALID_REPLY), env, "hard", max_steps=3))
    score = result.score
    out = capsys.readouterr().out

    state = env.get_project_state()
    assert state.day == 3 and not env.env._done
    assert score == grade_hard(state)
    assert _final_score(out) == round(score, 2)
    assert "[WARN] task=hard stopped after 3 steps without finishing" in out
    assert "[ERROR]" not in out


def test_an_episode_that_finishes_is_scored_by_the_environment(capsys):
    env = InProcessEnv()
    result = asyncio.run(run_task(StubClient(lambda n: VALID_REPLY), env, "easy"))
    score = result.score
    assert result.error is None
    assert env.env._done
    assert score == env.env._create_observation().final_score
    assert "[WARN]" not in capsys.readouterr().out


def test_an_episode_cut_short_without_access_to_the_state_is_an_error(capsys):
    result = asyncio.run(
        run_task(StubClient(lambda n: VALID_REPLY), RemoteLikeEnv(), "easy", max_steps=2)
    )
    out = capsys.readouterr().out
    assert result.score == 0.0
    assert result.error is not None and "UngradableEpisodeError" in result.error
    assert "[ERROR]" in out and "step limit" in out


class FakeDockerClient:
    """Stands in for AdaptiveProjectManagerClient in main(): no Docker."""

    closed = False

    @classmethod
    async def from_docker_image(cls, image: str) -> "InProcessEnv":
        env = InProcessEnv()

        async def close() -> None:
            cls.closed = True

        env.close = close  # type: ignore[attr-defined]
        return env


class MediumFailsClient(StubClient):
    """Answers with a valid action, except that every call on the medium scenario fails."""

    def __init__(self, **kwargs):
        super().__init__(lambda n: VALID_REPLY)

    def _create(self, **kwargs):
        # The prompt's header is "=== Day d / total ==="; medium has 18 days, easy 12, hard 22.
        if "/ 18 ===" in kwargs["messages"][1]["content"]:
            raise RuntimeError("model overloaded")
        return super()._create(**kwargs)


@pytest.fixture
def patched_main(monkeypatch):
    """inference.main() with MediumFailsClient as the LLM and an in-process environment."""
    FakeDockerClient.closed = False
    monkeypatch.setattr(inference, "OpenAI", MediumFailsClient)
    monkeypatch.setattr(inference, "AdaptiveProjectManagerClient", FakeDockerClient)
    return inference.main


def _tasks_run(out: str) -> List[str]:
    return re.findall(r"^\[START\] task=(\S+)", out, re.M)


def test_main_exits_0_when_every_episode_succeeds(patched_main, capsys):
    # The medium failures fall back to the heuristic, so no episode fails.
    assert asyncio.run(patched_main([])) == 0
    out = capsys.readouterr().out
    assert _tasks_run(out) == ["easy", "medium", "hard"]
    assert "errors=0" in out
    assert "[STATS] task=medium" in out and "[STATS] task=medium steps=0" not in out
    assert FakeDockerClient.closed


def test_main_stops_and_exits_1_at_the_first_failed_episode(patched_main, capsys):
    assert asyncio.run(patched_main(["--no-fallback"])) == 1
    captured = capsys.readouterr()
    assert _tasks_run(captured.out) == ["easy", "medium"]
    assert "[ERROR] task=medium LLMActionError" in captured.out
    assert re.search(r"^\[END\] task=medium score=0.00$", captured.out, re.M)
    assert "[SUMMARY]" in captured.out and "errors=1" in captured.out
    assert "--keep-going" in captured.err
    assert FakeDockerClient.closed


def test_main_with_keep_going_scores_the_failure_0_and_exits_0(patched_main, capsys):
    assert asyncio.run(patched_main(["--no-fallback", "--keep-going"])) == 0
    out = capsys.readouterr().out
    assert _tasks_run(out) == ["easy", "medium", "hard"]
    assert "errors=1" in out


def test_run_tasks_reports_the_average_over_the_episodes_run(capsys):
    easy = asyncio.run(run_task(StubClient(lambda n: VALID_REPLY), InProcessEnv(), "easy")).score
    capsys.readouterr()
    status = asyncio.run(
        run_tasks(
            StubClient(lambda n: VALID_REPLY), InProcessEnv(), ["easy", "nope"], keep_going=True
        )
    )
    out = capsys.readouterr().out
    assert status == 0
    assert "[ERROR] task=nope" in out
    assert f"[SUMMARY] average_score={easy / 2:.2f} errors=1" in out
