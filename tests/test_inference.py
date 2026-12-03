"""Tests for the LLM baseline script, inference.py, with a stub LLM client (plan #81+).

No real endpoint is called: StubClient stands in for openai.OpenAI and
InProcessEnv for the Docker-backed AdaptiveProjectManagerClient.
"""

import asyncio
import json
import re
from types import SimpleNamespace
from typing import Callable, List, Optional, Union

import httpx
import openai
import pytest

import inference
from apm_env.graders import grade_hard
from apm_env.models import ProjectAction, ProjectObservation
from apm_env.policies import CONTINGENCIES
from apm_env.server.environment import AdaptiveProjectManagerEnv
from inference import (
    EpisodeStats,
    LLMActionError,
    LLMConfig,
    get_model_action,
    request_completion,
    run_task,
    run_tasks,
)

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
        ('{"assignments": [], "contingency": "none"}', "parse_errors"),
        ('{"assignments": "emp_1->task_1"}', "parse_errors"),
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
    # An image is configured, so main() runs the environment "in Docker"
    monkeypatch.setattr(inference, "IMAGE_FROM_ENV", "test-image")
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


# ---------------------------------------------------------------------------
# Retries, timeouts and command-line options (plan #87)
# ---------------------------------------------------------------------------

_REQUEST = httpx.Request("POST", "https://llm.invalid/v1/chat/completions")


def _status_error(status: int) -> openai.APIStatusError:
    response = httpx.Response(status, request=_REQUEST)
    return openai.APIStatusError(f"HTTP {status}", response=response, body=None)


MESSAGES = [{"role": "user", "content": "hi"}]


@pytest.mark.parametrize(
    "error",
    [
        openai.APITimeoutError(request=_REQUEST),
        openai.APIConnectionError(request=_REQUEST),
        _status_error(408),
        _status_error(429),
        _status_error(500),
        _status_error(503),
    ],
    ids=lambda e: type(e).__name__ + getattr(e, "message", ""),
)
def test_transient_errors_are_retried_with_exponential_backoff(error):
    client = StubClient(lambda n: error if n <= 3 else VALID_REPLY)
    stats = EpisodeStats()
    delays: List[float] = []
    config = LLMConfig(max_retries=3, backoff_initial=1.0)
    reply = request_completion(client, MESSAGES, config, stats, sleep=delays.append)
    assert reply == VALID_REPLY
    assert len(client.calls) == 4
    assert delays == [1.0, 2.0, 4.0]
    assert stats.retries == 3


def test_backoff_is_capped():
    config = LLMConfig(backoff_initial=1.0, backoff_max=30.0)
    assert [config.backoff(n) for n in range(1, 8)] == [1, 2, 4, 8, 16, 30, 30]


def test_retries_give_up_with_the_last_error():
    errors = [_status_error(500), _status_error(502), _status_error(503)]
    client = StubClient(lambda n: errors[n - 1])
    delays: List[float] = []
    with pytest.raises(openai.APIStatusError) as raised:
        request_completion(client, MESSAGES, LLMConfig(max_retries=2), sleep=delays.append)
    assert raised.value.status_code == 503
    assert len(client.calls) == 3 and delays == [1.0, 2.0]


@pytest.mark.parametrize(
    "error", [_status_error(400), _status_error(401), _status_error(404), RuntimeError("bug")]
)
def test_other_errors_are_not_retried(error):
    client = StubClient(lambda n: error)
    delays: List[float] = []
    # text: no response_format, which a 400 would switch off (and retry once)
    config = LLMConfig(max_retries=3, response_format="text")
    with pytest.raises(type(error)):
        request_completion(client, MESSAGES, config, sleep=delays.append)
    assert len(client.calls) == 1 and delays == []


def test_requests_use_the_configured_model_sampling_and_timeout():
    client = StubClient(lambda n: VALID_REPLY)
    config = LLMConfig(model="m-1", temperature=0.9, max_tokens=77, timeout=12.5)
    request_completion(client, MESSAGES, config)
    (call,) = client.calls
    assert (call["model"], call["temperature"], call["max_tokens"], call["timeout"]) == (
        "m-1",
        0.9,
        77,
        12.5,
    )
    assert call["messages"] == MESSAGES


def test_a_retried_request_that_succeeds_is_not_a_fallback(easy_env, capsys):
    client = StubClient(
        lambda n: openai.APITimeoutError(request=_REQUEST) if n == 1 else VALID_REPLY
    )
    stats = EpisodeStats()
    config = LLMConfig(backoff_initial=0.0)
    action = _model_action(client, easy_env.reset(), stats, config=config)
    assert action == ProjectAction()
    assert stats == EpisodeStats(llm_actions=1, retries=1)
    assert "[RETRY] attempt 2/4" in capsys.readouterr().err


def test_a_request_failing_after_its_retries_is_one_api_error(easy_env, capsys):
    client = StubClient(lambda n: _status_error(429))
    stats = EpisodeStats()
    _model_action(client, easy_env.reset(), stats, config=LLMConfig(backoff_initial=0.0))
    assert len(client.calls) == 4
    assert stats == EpisodeStats(api_errors=1, retries=3)


def test_command_line_defaults_come_from_the_environment(monkeypatch):
    monkeypatch.setattr(inference, "MODEL_NAME", "env-model")
    monkeypatch.setattr(inference, "API_BASE_URL", "https://env.invalid/v1")
    args = inference.parse_args([])
    assert args.model == "env-model" and args.base_url == "https://env.invalid/v1"
    assert (args.temperature, args.max_tokens) == (inference.TEMPERATURE, inference.MAX_TOKENS)
    assert (args.timeout, args.retries) == (inference.REQUEST_TIMEOUT, inference.MAX_RETRIES)
    assert args.tasks == ["easy", "medium", "hard"] and args.max_steps == inference.MAX_STEPS


@pytest.mark.parametrize(
    "argv", [["--max-steps", "0"], ["--retries", "-1"], ["--timeout", "0"], ["--temperature", "x"]]
)
def test_command_line_rejects_bad_values(argv):
    with pytest.raises(SystemExit):
        inference.parse_args(argv)


def test_main_applies_the_command_line_options(monkeypatch, capsys):
    made: List[dict] = []

    class RecordingClient(StubClient):
        def __init__(self, **kwargs):
            made.append(kwargs)
            super().__init__(lambda n: VALID_REPLY)

    monkeypatch.setattr(inference, "OpenAI", RecordingClient)
    monkeypatch.setattr(inference, "AdaptiveProjectManagerClient", FakeDockerClient)
    argv = [
        "--docker",
        "--model",
        "cli-model",
        "--base-url",
        "https://cli.invalid/v1",
        "--temperature",
        "0.0",
        "--max-tokens",
        "64",
        "--timeout",
        "7",
        "--retries",
        "1",
        "--tasks",
        "hard",
        "--max-steps",
        "2",
    ]
    assert asyncio.run(inference.main(argv)) == 0
    out = capsys.readouterr().out

    (client_kwargs,) = made
    assert client_kwargs["base_url"] == "https://cli.invalid/v1"
    assert client_kwargs["timeout"] == 7.0
    assert client_kwargs["max_retries"] == 0  # retries are ours, not the SDK's
    assert _tasks_run(out) == ["hard"]
    assert "[WARN] task=hard stopped after 2 steps" in out
    assert len(re.findall(r"^\[STEP\]", out, re.M)) == 2


# ---------------------------------------------------------------------------
# Structured output (plan #88)
# ---------------------------------------------------------------------------

jsonschema = pytest.importorskip("jsonschema")


def test_the_action_schema_is_strict_and_follows_project_action():
    schema = inference.action_json_schema()
    assert schema["additionalProperties"] is False
    # Fields of optional mechanics that are off (mitigate_risks) are left out
    assert schema["required"] == [
        "assignments",
        "reprioritized_tasks",
        "contingency_action",
        "rest",
    ]
    assert "metadata" not in schema["properties"]
    item = schema["properties"]["assignments"]["items"]
    assert item["additionalProperties"] is False
    assert item["required"] == ["employee_id", "task_id"]
    enum = schema["properties"]["contingency_action"]["enum"]
    assert tuple(enum) == CONTINGENCIES
    assert "$ref" not in json.dumps(schema) and '"default"' not in json.dumps(schema)


def test_the_schema_accepts_exactly_what_project_action_accepts():
    validator = jsonschema.Draft202012Validator(inference.action_json_schema())
    good = {
        "assignments": [{"employee_id": "emp_1", "task_id": "task_1"}],
        "reprioritized_tasks": ["task_2"],
        "contingency_action": "hire_contractor",
        "rest": ["emp_2"],
    }
    validator.validate(good)
    assert inference.parse_action_response(json.dumps(good)) == ProjectAction(**good)
    for bad in (
        {**good, "contingency_action": "panic"},
        {**good, "reasoning": "because"},
        {**good, "assignments": [{"employee_id": "emp_1"}]},
    ):
        assert not validator.is_valid(bad)
        assert inference.parse_action_response(json.dumps(bad)) is None


def test_requests_ask_for_the_action_schema_by_default():
    client = StubClient(lambda n: VALID_REPLY)
    request_completion(client, MESSAGES, LLMConfig())
    (call,) = client.calls
    assert call["response_format"] == {
        "type": "json_schema",
        "json_schema": {
            "name": "project_action",
            "strict": True,
            "schema": inference.action_json_schema(),
        },
    }


def test_json_object_and_text_formats():
    client = StubClient(lambda n: VALID_REPLY)
    request_completion(client, MESSAGES, LLMConfig(response_format="json_object"))
    request_completion(client, MESSAGES, LLMConfig(response_format="text"))
    assert client.calls[0]["response_format"] == {"type": "json_object"}
    assert "response_format" not in client.calls[1]


@pytest.mark.parametrize("status", [400, 422])
def test_an_endpoint_rejecting_the_format_falls_back_to_text(status, capsys):
    def reply(n: int) -> Reply:
        return _status_error(status) if n == 1 else VALID_REPLY

    client = StubClient(reply)
    config = LLMConfig()
    stats = EpisodeStats()
    assert request_completion(client, MESSAGES, config, stats) == VALID_REPLY
    assert "response_format" in client.calls[0] and "response_format" not in client.calls[1]
    assert config.response_format == "text"  # and stays so for later requests
    assert stats.retries == 0
    assert "[WARN] the endpoint rejected response_format=json_schema" in capsys.readouterr().err
    request_completion(client, MESSAGES, config)
    assert "response_format" not in client.calls[2]


def test_a_400_without_a_format_is_raised():
    client = StubClient(lambda n: _status_error(400))
    with pytest.raises(openai.APIStatusError):
        request_completion(client, MESSAGES, LLMConfig())
    assert len(client.calls) == 2  # with the format, then without


@pytest.mark.parametrize(
    "reply",
    [
        VALID_REPLY,
        "```json\n" + VALID_REPLY + "\n```",
        "Here is my action: " + VALID_REPLY + " Good luck!",
    ],
)
def test_plain_text_replies_are_still_parsed(reply):
    assert inference.parse_action_response(reply) == ProjectAction()


@pytest.mark.parametrize(
    "reply", ["[]", '"none"', "{not json}", '{"metadata": {"x": 1}}', "", "} nothing {"]
)
def test_replies_that_are_not_an_action_object_are_rejected(reply):
    assert inference.parse_action_response(reply) is None


def test_the_command_line_sets_the_response_format(monkeypatch):
    assert inference.parse_args([]).response_format == "json_schema"
    assert inference.parse_args(["--response-format", "text"]).response_format == "text"
    with pytest.raises(SystemExit):
        inference.parse_args(["--response-format", "xml"])


# ---------------------------------------------------------------------------
# Running without Docker (plan #90)
# ---------------------------------------------------------------------------


class NoDockerClient:
    """Fails the test if main() tries to start a container."""

    @classmethod
    async def from_docker_image(cls, image: str):
        raise AssertionError(f"tried to start Docker image {image}")


@pytest.mark.parametrize(
    "image, argv, expected",
    [
        (None, [], "in-process"),
        ("some-image", [], "docker"),
        ("some-image", ["--in-process"], "in-process"),
        (None, ["--docker"], "docker"),
    ],
)
def test_environment_mode(monkeypatch, image, argv, expected):
    monkeypatch.setattr(inference, "IMAGE_FROM_ENV", image)
    assert inference.environment_mode(inference.parse_args(argv)) == expected


def test_in_process_and_docker_exclude_each_other():
    with pytest.raises(SystemExit):
        inference.parse_args(["--in-process", "--docker"])


@pytest.mark.parametrize("argv", [[], ["--in-process"]])
def test_main_runs_in_process_without_docker(monkeypatch, capsys, argv):
    monkeypatch.setattr(inference, "OpenAI", lambda **kw: StubClient(lambda n: VALID_REPLY))
    monkeypatch.setattr(inference, "AdaptiveProjectManagerClient", NoDockerClient)
    monkeypatch.setattr(inference, "IMAGE_FROM_ENV", None if not argv else "some-image")
    assert asyncio.run(inference.main([*argv, "--tasks", "hard", "--max-steps", "3"])) == 0
    captured = capsys.readouterr()
    assert "[INFO] environment: in-process" in captured.err
    # In-process, an episode cut short by the step limit can be graded
    assert "[WARN] task=hard stopped after 3 steps" in captured.out
    assert "errors=0" in captured.out


# ---------------------------------------------------------------------------
# The CEO email only with --verbose (plan #92)
# ---------------------------------------------------------------------------

LOG_LINE = re.compile(r"^\[(START|STEP|STATS|END|SUMMARY|WARN|ERROR)\] ")


def test_stdout_has_only_structured_lines_by_default(monkeypatch, capsys):
    monkeypatch.setattr(inference, "OpenAI", lambda **kw: StubClient(lambda n: VALID_REPLY))
    assert asyncio.run(inference.main(["--in-process"])) == 0
    captured = capsys.readouterr()
    lines = captured.out.splitlines()
    assert lines and all(LOG_LINE.match(line) for line in lines), [
        line for line in lines if not LOG_LINE.match(line)
    ]
    assert "CEO" not in captured.out + captured.err


def test_verbose_prints_the_ceo_email_on_stderr(monkeypatch, capsys):
    monkeypatch.setattr(inference, "OpenAI", lambda **kw: StubClient(lambda n: VALID_REPLY))
    assert asyncio.run(inference.main(["--in-process", "--verbose", "--tasks", "easy"])) == 0
    captured = capsys.readouterr()
    assert "CEO" not in captured.out
    assert captured.err.count("=== NEW MESSAGE FROM CEO ===") == 1
    # Doing nothing on easy finishes nothing
    assert "Utter failure." in captured.err


@pytest.mark.parametrize(
    "completion, burnout, budget, opening",
    [
        (1.0, 0.2, 100.0, "Brilliant work."),
        (1.0, 0.85, 100.0, "The product shipped"),
        (0.3, 0.2, 100.0, "Utter failure."),
        (0.8, 0.2, -5.0, "You delivered it"),
        (0.8, 0.2, 100.0, "The project finished"),
    ],
)
def test_ceo_email(completion, burnout, budget, opening):
    obs = ProjectObservation(
        project_completion=completion, average_burnout=burnout, budget_remaining=budget
    )
    assert inference.ceo_email(obs).startswith(opening)


def test_main_without_an_api_key_exits_2_with_a_hint(monkeypatch, capsys):
    for name in ("HF_TOKEN", "API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(inference, "API_KEY", None)
    monkeypatch.setattr(inference, "AdaptiveProjectManagerClient", NoDockerClient)
    assert asyncio.run(inference.main(["--in-process"])) == 2
    err = capsys.readouterr().err
    assert "HF_TOKEN" in err and "scripts/evaluate.py" in err
    assert "Traceback" not in err
