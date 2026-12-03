"""
Inference Script for Adaptive Project Manager Environment
=========================================================

Runs an LLM agent (any OpenAI-compatible endpoint) on the easy, medium and
hard scenarios and prints a structured log of every episode.

Configuration (environment variables or a local .env file):
    API_BASE_URL   The API endpoint for the LLM (default for --base-url).
    MODEL_NAME     The model identifier to use for inference (default for --model).
    HF_TOKEN       Your Hugging Face / API key.
    LOCAL_IMAGE_NAME (or IMAGE_NAME)
                   Docker image of the environment. When set, the episodes
                   run in a container started from it; when unset, the
                   environment runs in this process (no Docker needed).

Command-line options:
    --model NAME, --base-url URL
                   Override MODEL_NAME / API_BASE_URL.
    --temperature T, --max-tokens N
                   Sampling settings (default 0.3 and 500).
    --timeout SECONDS
                   Per-request timeout (default 60).
    --retries N    Retries of a failed LLM request (timeouts, connection
                   errors, 408/409/429 and 5xx responses) with exponential
                   backoff: 1s, 2s, 4s, ... capped at 30s (default 3). Other
                   errors (e.g. 400, 401) are not retried.
    --response-format {json_schema,json_object,text}
                   How the reply is constrained to the action's JSON schema
                   (default json_schema: OpenAI structured outputs, strict).
                   json_object asks only for some JSON object; text sends no
                   response_format. If the endpoint rejects the format (HTTP
                   400/422), the run switches to text and says so on stderr.
                   Either way the reply is validated against ProjectAction.
    --prompt-features FEATURE...
                   Optional sections of the daily prompt (default: none):
                   dependency_graph (what each open task unblocks),
                   critical_path (longest chain of remaining work vs. days
                   left), events (the last 3 days' messages),
                   reward_breakdown (the previous step's reward by
                   component), or all. scripts/prompt_ablation.py compares
                   them.
    --in-process, --docker
                   Run the environment in this process, or in the Docker
                   image (LOCAL_IMAGE_NAME / IMAGE_NAME, else the default
                   image), whatever is configured. The simulation is the
                   same; in-process also lets an episode cut short by
                   --max-steps be graded.
    --tasks ID...  Scenarios to run (default: easy medium hard).
    --max-steps N  Steps per episode before it is cut short and graded on its
                   last state (default 50).
    --no-fallback  Fail the episode when the LLM call fails or its reply can't
                   be parsed, instead of playing that day with the heuristic
                   policy.
    --keep-going   When an episode fails, score it 0 and go on with the next
                   task, exiting with status 0. Without it the script stops at
                   the first failed episode and exits with status 1.
    --trajectories DIR
                   Also write each episode to DIR as JSONL
                   (llm_<model>_<task>.jsonl; schema in docs/TRAJECTORIES.md).
                   Each step's "info" says whether the heuristic fallback
                   chose the action.

    --verbose      Also print the CEO's post-mortem email after each episode,
                   on stderr.

Exit status: 0 on success, 1 when an episode failed, 2 when no API key is set
(the heuristic policy needs none: scripts/evaluate.py).

STDOUT FORMAT:
    [START] task=<task_name>
    [STEP] day=<n> action={...} reward=<0.00>
    [STATS] task=<task_name> steps=<n> llm_actions=<n> fallbacks=<n> api_errors=<n> parse_errors=<n> retries=<n>
    [END] task=<task_name> score=<score>
    [SUMMARY] average_score=<score> errors=<n>

A failed episode prints [ERROR] task=<task_name> <exception> before its
[STATS] and [END] lines (score 0). A [WARN] line reports an episode graded
after being cut short by --max-steps. Nothing else is written to stdout;
retries, warnings about the endpoint and --verbose output go to stderr.

A fallback is a day the heuristic policy played because the LLM call raised
(api_errors) or its reply was not a valid action (parse_errors: not JSON, or
JSON that fails ProjectAction's schema validation). A score with
fallbacks > 0 is partly the heuristic's, not the model's. api_errors counts
requests that still failed after their retries; retries counts the retried
attempts. Each retry is also reported on stderr as a [RETRY] line.
"""

import argparse
import asyncio
import inspect
import json
import os
import sys
import textwrap
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Type, Union

import openai
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam
from openenv.core.client_types import StepResult

from apm_env.client import AdaptiveProjectManagerClient
from apm_env.graders import GRADER_REGISTRY
from apm_env.graders.base_grader import QUALITY_WEIGHT
from apm_env.graders.hard_grader import (
    BURNOUT_PENALTY_THRESHOLD as HARD_BURNOUT_PENALTY_THRESHOLD,
)
from apm_env.models import (
    EmployeeState,
    ProjectAction,
    ProjectObservation,
    ProjectState,
    RiskState,
    StakeholderState,
    TaskState,
)
from apm_env.names import DEFAULT_IMAGE
from apm_env.policies import heuristic_action
from apm_env.server.environment import AdaptiveProjectManagerEnv
from apm_env.tasks.skills import EXACT_MATCH, RELATED_MATCH, RELATED_SKILL_PAIRS
from apm_env.trajectories import TrajectoryWriter, trajectory_filename


def load_local_env_file(path: str = ".env") -> None:
    env_path = Path(__file__).resolve().parent / path
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


load_local_env_file()

# The Docker image configured in the environment, if any. When one is set
# the environment runs in it by default; otherwise in-process (--docker /
# --in-process override this; see environment_mode).
IMAGE_FROM_ENV = os.getenv("LOCAL_IMAGE_NAME") or os.getenv("IMAGE_NAME")
IMAGE_NAME = IMAGE_FROM_ENV or DEFAULT_IMAGE
API_KEY = os.getenv("HF_TOKEN") or os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY")

API_BASE_URL = os.getenv("API_BASE_URL") or "https://router.huggingface.co/v1"
MODEL_NAME = os.getenv("MODEL_NAME") or "Qwen/Qwen2.5-72B-Instruct"

TASKS = ["easy", "medium", "hard"]
MAX_STEPS = 50  # Maximum steps per task
TEMPERATURE = 0.3
MAX_TOKENS = 500
REQUEST_TIMEOUT = 60.0  # seconds per LLM request
MAX_RETRIES = 3  # retries of a failed request, after the first attempt
BACKOFF_INITIAL = 1.0  # seconds before the first retry; doubles each time
BACKOFF_MAX = 30.0
# How replies are constrained to the action schema (--response-format)
RESPONSE_FORMATS = ("json_schema", "json_object", "text")
RESPONSE_FORMAT = "json_schema"

# Final-score weights of the base grader (graders/base_grader.py); the
# graders hard-code them, tests/test_system_prompt.py checks they still match.
SCORE_WEIGHTS = {
    "completion": 0.35,
    "deadline": 0.25,
    "budget": 0.15,
    "team_health": 0.15,
    "satisfaction": 0.10,
}
# Engine costs that are literals rather than SimConfig fields
# (engine/budget.py, engine/contingency.py); also checked by the tests.
CONTRACTOR_HIRE_FEE_DAYS = 2.0  # one-time fee, in days of the daily burn rate
CONTRACTOR_DAILY_SHARE = 0.5  # contractor's daily cost, share of the daily burn rate
OVERTIME_COST_PREMIUM = 0.3  # extra staff cost on an overtime day


def _pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def _num(x: float) -> str:
    return f"{x:g}"


def optional_mechanics(
    env_cls: Union[Type[AdaptiveProjectManagerEnv], AdaptiveProjectManagerEnv],
) -> List[str]:
    """
    Prompt lines for the optional mechanics enabled on ``env_cls``.

    The optional mechanics (SimConfig's Phase 6 options) are off by default,
    so the shipped scenarios' prompt has none of these lines; a mechanic is
    only described when it is on, so the prompt never mentions rules the
    episode doesn't have.
    """
    e = env_cls
    lines: List[str] = []
    if e.STOCHASTIC_RISKS:
        lines.append(
            "RANDOM RISKS: each project risk happens on its trigger day only with its "
            "probability; when it doesn't happen, the disruption it forecasts is skipped."
        )
    if e.RISK_MITIGATION:
        impact = e.RISK_MITIGATION_IMPACT
        effect = (
            "is prevented"
            if impact <= 0
            else f"keeps {_pct(impact)} of its impact (absences shortened, rounded down; extra "
            "effort and new tasks smaller; burnout slowdowns milder), or none if that rounds to "
            "nothing"
        )
        lines.append(
            f'RISK MITIGATION: "mitigate_risks" lists risk ids to mitigate today, each for '
            f"${e.RISK_MITIGATION_COST:,.0f} of budget. A risk can be mitigated once, before its "
            "trigger day, if a disruption is scheduled for it. A mitigated risk's disruption "
            f"{effect}. Mitigation earns no reward itself and doesn't change whether a risk happens."
        )
    if e.SKILL_PRACTICE:
        lines.append(
            "PRACTICE: each day an employee works on a task whose required skill has a "
            f"proficiency level for them, that level rises by {_num(e.SKILL_PRACTICE_RATE)} "
            f"(up to {_num(e.SKILL_PRACTICE_CAP)}), from the next day on."
        )
    if e.CONTRACTOR_LEAD_TIME > 0:
        lines.append(
            f'HIRING LEAD TIME: a contractor hired with "hire_contractor" starts working '
            f"{e.CONTRACTOR_LEAD_TIME} day(s) later; the fee is paid at once, the daily cost "
            "only from their first day."
        )
    if e.CONTRACTOR_RELEASE:
        lines.append(
            'RELEASING THE CONTRACTOR: "release_contractor": true lets the contractor go '
            "(also before they start): their daily cost stops and they leave their task. The "
            "fee is not refunded and no contractor can be hired again."
        )
    if e.SCOPE_NEGOTIATION:
        cost = e.SCOPE_CUT_SATISFACTION_COST
        lines.append(
            'SCOPE NEGOTIATION: "cut_scope" lists task ids to negotiate out of the project '
            "today. Only unfinished tasks off the critical path that no unfinished task depends "
            "on can be cut. A cut task is dropped for good, frees its employees and counts as "
            "undelivered (no completion credit), and a project with dropped tasks earns no "
            "early-finish bonus. Each cut lowers stakeholder satisfaction by "
            f"{_num(cost)} x priority (critical 1, high 0.75, medium 0.5, low 0.25) x the share "
            "of the task not yet worked (work already done is delivered: a split). Use it to "
            "free people for the critical path, not to raise the score."
        )
    if e.QUALITY_TRACKING:
        lines.append(
            "QUALITY: each day's work on a task has a quality: the workers' average skill match "
            f"(x {_num(e.QUALITY_BURNOUT_FACTOR)} for a worker above "
            f"{_num(e.BURNOUT_PRODUCTIVITY_THRESHOLD)} burnout), x "
            f"{_num(e.QUALITY_OVERTIME_FACTOR)} on an overtime day; with 2+ people on the task, "
            f"review recovers {_pct(e.QUALITY_PAIR_BONUS)} of what is missing. A done task's "
            "quality is the average over its work. When the project ends it is released: each "
            f"done task escapes a bug with probability (1 - quality) x {_num(e.QUALITY_BUG_RATE)}, "
            "and the quality score is the share of the delivered effort that shipped clean (0 if "
            f"nothing was delivered). The final score is {_num(1 - QUALITY_WEIGHT)} x the score "
            f"above + {_num(QUALITY_WEIGHT)} x the quality score."
        )
    project = e._project_state if isinstance(e, AdaptiveProjectManagerEnv) else None
    if project is not None and project.stakeholders:
        lines.append(
            "STAKEHOLDERS: this project has several stakeholders (listed in each day's "
            "STAKEHOLDERS section), each caring about some tasks with a weight. Each one's "
            "satisfaction moves daily with their own weighted share of delivered effort against "
            "the calendar (+0.02 on schedule, else -0.1 x the gap), and the stakeholder "
            "satisfaction in the score is their influence-weighted average, so their priorities "
            "may conflict. A scope cut lowers only the stakeholders who care about the task "
            "(everyone if nobody does); emergency funding lowers everyone."
        )
    if e.PARTIAL_OBSERVABILITY:
        noise = e.OBSERVATION_NOISE
        lines.append(
            "PARTIAL OBSERVABILITY: effort figures are estimates. Each task's effort (original "
            f"and remaining, and effort changes in messages) is shown x a fixed factor between "
            f"{_num(1 - noise)} and {_num(1 + noise)} that you don't know, drawn once per task; "
            "project completion uses the same estimates. Risks are only listed once they have "
            "happened. The work, the reward and the score use the true values."
        )
    if e.WEEKENDS:
        off = sorted(e.WEEKEND_DAYS)
        off_days = [d for d in range(1, 22) if (d - 1) % 7 + 1 in off]
        weekend_cost = (
            "cost nothing"
            if e.WEEKEND_COST_SHARE <= 0
            else f"cost {_pct(e.WEEKEND_COST_SHARE)} of a working day"
        )
        lines.append(
            f"WEEKENDS: days {', '.join(map(str, off))} of every 7-day week (project days "
            f"{', '.join(map(str, off_days))}, ...) are not worked: no progress and no "
            f"overtime, everyone at work recovers {_num(e.REST_RECOVERY_RATE)} burnout, and "
            f"they {weekend_cost}. They still count toward the deadline, scheduled events still happen, "
            "and assignments made on them take effect for the next working day. Stakeholders "
            "measure the schedule in working days."
        )
    if e.COMMUNICATION_OVERHEAD > 0:
        rate = e.COMMUNICATION_OVERHEAD
        examples = ", ".join(
            f"{_pct(1 / (1 + rate * n * (n - 1) / 2))} with {n}" for n in (3, 5, 8)
        )
        lines.append(
            "COMMUNICATION OVERHEAD: on top of the coordination tax, all work each day is "
            f"multiplied by 1 / (1 + {_num(rate)} x n(n-1)/2), where n is the number of people "
            f"working that day (assigned to a task in progress): {examples} people. Fewer "
            "people working in parallel communicate more efficiently."
        )
    return lines


def build_system_prompt(
    env_cls: Union[Type[AdaptiveProjectManagerEnv], AdaptiveProjectManagerEnv] = (
        AdaptiveProjectManagerEnv
    ),
) -> str:
    """
    The system prompt, with every number taken from the simulation's constants.

    The mechanics it describes are the environment's; the numbers come from
    the constants on ``env_cls`` (SimConfig's defaults) and the constants
    above, so tuning the simulation updates the prompt. ``env_cls`` may also
    be an environment after reset(), whose constants include its scenario's
    sim_config: then the prompt also describes the optional mechanics the
    scenario turns on (optional_mechanics). SYSTEM_PROMPT is built from the
    class, i.e. the shipped scenarios, which turn none on.
    """
    e = env_cls
    coordination = [1 / (1 + e.COORDINATION_OVERHEAD * (n - 1)) for n in (2, 3, 4)]
    coord_lines = ", ".join(
        f"{_pct(f)} each with {n} ({n * f:.2f}x one worker)"
        for n, f in zip((2, 3, 4), coordination)
    )
    related = ", ".join(f"{a}/{b}" for a, b in RELATED_SKILL_PAIRS)
    w = SCORE_WEIGHTS
    terminal = e.REWARD_TERMINAL_SCORE / e.REWARD_NORMALIZE_FACTOR
    funding = f"${e.EMERGENCY_FUNDING_AMOUNT:,.0f}"
    body = textwrap.dedent(f"""
        You are a project manager AI for a software development project. Each step is one working day. Your goal is to maximize the final project score by delivering the work before the deadline while managing budget, team health and stakeholder satisfaction.

        You must respond with a valid JSON action with this structure:
        {{
            "assignments": [{{"employee_id": "emp_X", "task_id": "task_Y"}}, ...],
            "reprioritized_tasks": [],
            "contingency_action": "none",
            "rest": []
        }}
        Assignments persist: an employee keeps working on a task until it is done or you assign them elsewhere, so you only need to list changes. Assignments to unavailable employees, or to blocked, done, cancelled or deferred tasks, are rejected.

        SCORING (0 to 1, computed when the episode ends):
        - {_num(w["completion"])} x completion: done tasks weighted by their original priority (critical 4, high 3, medium 2, low 1); deferred tasks count as undelivered.
        - {_num(w["deadline"])} x deadline: 0 unless every original critical-path task is done; then 0.8 plus up to 0.2 for finishing early.
        - {_num(w["budget"])} x budget: 0.7 plus up to 0.3 for savings against the original budget; spending beyond it lowers the score.
        - {_num(w["team_health"])} x team health: 1 - average burnout at the end.
        - {_num(w["satisfaction"])} x stakeholder satisfaction: rises while critical-path delivery keeps pace with the calendar, falls while it lags.
        Scenario graders add small bonuses for some tasks; the hard one also subtracts extra when average burnout ends above {_num(HARD_BURNOUT_PENALTY_THRESHOLD)}. The final step pays a reward of {_num(terminal)} x the final score, so the score is what counts.

        MECHANICS:
        1. DEPENDENCIES: a task can't start until all its dependencies are done. Prioritize tasks that unblock the most downstream work. Some tasks are mutually exclusive (e.g. buy vs build): finishing one cancels the other and unblocks the shared downstream tasks.
        2. SKILL MATCHING: an employee with the required skill works at {_pct(EXACT_MATCH)}; one with a related skill at {_pct(RELATED_MATCH)} (related pairs: {related}); anyone else contributes nothing.
        3. RAMP-UP: an employee's first day on a new task runs at {_pct(e.RAMP_UP_PENALTY)}. Moving someone off an unfinished task also costs a reassignment penalty.
        4. COORDINATION TAX: with n people on one task, each works at 1 / (1 + {_num(e.COORDINATION_OVERHEAD)} x (n - 1)) of their speed: {coord_lines}.
        5. EFFORT UNCERTAINTY: a task's true effort is revealed when it starts, between {_num(e.EFFORT_UNCERTAINTY_MIN)}x and {_num(e.EFFORT_UNCERTAINTY_MAX)}x the estimate.
        6. TECHNICAL DEBT (medium- and hard-tier scenarios): a task finished by a single employee whose skill match (x {_num(e.TECH_DEBT_OVERTIME_PENALTY)} on an overtime day) is below {_num(e.TECH_DEBT_QUALITY_THRESHOLD)} spawns a high-priority bug task with {_pct(e.TECH_DEBT_BUG_EFFORT_RATIO)} of its effort {e.TECH_DEBT_MIN_DELAY}-{e.TECH_DEBT_MAX_DELAY} days later. Tasks finished with 2+ people assigned (pair programming) never do.
        7. BURNOUT: an employee gains {_num(e.BURNOUT_WORK_RATE)} burnout per day of work (plus {_num(e.BURNOUT_OVERTIME_RATE)} on overtime days) and recovers {_num(e.BURNOUT_RECOVERY_RATE)} per day idle or away. "rest" gives the listed employees today off: they do no work today (they keep their task and are still paid) and recover {_num(e.REST_RECOVERY_RATE)} instead. Above {_num(e.BURNOUT_PRODUCTIVITY_THRESHOLD)} they work at {_pct(e.BURNOUT_PRODUCTIVITY_PENALTY)}. Average team burnout above {_num(e.PENALTY_BURNOUT_THRESHOLD)} costs reward every day. Scheduled burnout checks can slow employees down for several days when team burnout is high.
        8. FAILURE: the project fails early if the budget runs out, every available employee reaches {_num(e.BURNOUT_COLLAPSE_THRESHOLD)} burnout, every remaining task is blocked, or nobody can work. The days left to the deadline are then charged with no progress (running costs, falling stakeholder satisfaction), so failing early never helps.
        9. CONTINGENCY ACTIONS (one per day):
           - "request_overtime": today only. Productivity x{_num(e.OVERTIME_PRODUCTIVITY_BOOST)} (capped at x{_num(e.OVERTIME_PRODUCTIVITY_CAP)}), +{_num(e.BURNOUT_OVERTIME_RATE)} burnout for every assigned employee, +{_pct(OVERTIME_COST_PREMIUM)} staff cost and lower work quality.
           - "hire_contractor": once per episode. Adds employee "contractor_1" (scenario-specific skills, {_pct(e.CONTRACTOR_PRODUCTIVITY)} productivity) for a one-time fee of {_num(CONTRACTOR_HIRE_FEE_DAYS)}x the daily burn rate plus {_pct(CONTRACTOR_DAILY_SHARE)} of it per day.
           - "defer_low_priority_work": once per episode. Permanently drops every unfinished low-priority task (they count as undelivered) and frees their employees.
           - "request_emergency_funding": once per episode. Adds {funding} to the budget so the project can keep going, but stakeholder satisfaction drops by {_num(e.EMERGENCY_FUNDING_SATISFACTION_COST)} and the budget score still uses the original budget. Later requests are refused.
           - "none": the default.
        10. ESCALATION: "reprioritized_tasks" raises tasks to critical, at most {e.MAX_REPRIORITIZATIONS} per episode. It does not change how a task is scored; its main use is keeping a low-priority task from being deferred.
    """).strip()
    extras = [f"{n}. {line}" for n, line in enumerate(optional_mechanics(e), start=11)]
    return "\n".join([body, *extras, "", "Reply ONLY with the JSON action, no other text."])


SYSTEM_PROMPT = build_system_prompt()


def log_start(task: str) -> None:
    print(f"[START] task={task}", flush=True)


def log_step(day: int, action: Dict, reward: float) -> None:
    action_str = json.dumps(action, separators=(",", ":"))
    print(f"[STEP] day={day} action={action_str} reward={reward:.2f}", flush=True)


def log_end(task: str, score: float) -> None:
    print(f"[END] task={task} score={score:.2f}", flush=True)


@dataclass
class EpisodeStats:
    """Where each day's action came from in one episode."""

    steps: int = 0
    llm_actions: int = 0
    api_errors: int = 0
    parse_errors: int = 0
    retries: int = 0

    @property
    def fallbacks(self) -> int:
        """Days the heuristic policy played instead of the LLM."""
        return self.api_errors + self.parse_errors


def log_stats(task: str, stats: EpisodeStats) -> None:
    print(
        f"[STATS] task={task} steps={stats.steps} llm_actions={stats.llm_actions} "
        f"fallbacks={stats.fallbacks} api_errors={stats.api_errors} "
        f"parse_errors={stats.parse_errors} retries={stats.retries}",
        flush=True,
    )


@dataclass
class LLMConfig:
    """How to call the LLM; the defaults come from the environment and the constants above."""

    model: str = field(default_factory=lambda: MODEL_NAME)
    temperature: float = TEMPERATURE
    max_tokens: int = MAX_TOKENS
    timeout: float = REQUEST_TIMEOUT
    max_retries: int = MAX_RETRIES
    backoff_initial: float = BACKOFF_INITIAL
    backoff_max: float = BACKOFF_MAX
    # "json_schema", "json_object" or "text"; see response_format_param().
    # request_completion switches it to "text" if the endpoint rejects it.
    response_format: str = RESPONSE_FORMAT

    def backoff(self, retry: int) -> float:
        """Seconds to wait before retry number ``retry`` (1, 2, ...)."""
        return min(self.backoff_initial * 2 ** (retry - 1), self.backoff_max)


# HTTP statuses worth retrying: request timeout, conflict, rate limit
RETRYABLE_STATUSES = {408, 409, 429}


def is_retryable(exc: BaseException) -> bool:
    """Whether a failed request may succeed if repeated (transient errors only)."""
    if isinstance(exc, openai.APIConnectionError):  # includes APITimeoutError
        return True
    if isinstance(exc, openai.APIStatusError):
        return exc.status_code in RETRYABLE_STATUSES or exc.status_code >= 500
    return False


# ProjectAction fields that belong to an optional mechanic -> the environment
# constant that turns it on. The LLM's action schema leaves a field out while
# its mechanic is off (the environment would refuse it anyway).
OPTIONAL_ACTION_FIELDS = {
    "mitigate_risks": "RISK_MITIGATION",
    "release_contractor": "CONTRACTOR_RELEASE",
    "cut_scope": "SCOPE_NEGOTIATION",
}


def action_json_schema(
    env_cls: Union[Type[AdaptiveProjectManagerEnv], AdaptiveProjectManagerEnv] = (
        AdaptiveProjectManagerEnv
    ),
) -> Dict[str, Any]:
    """
    The JSON schema of the reply the LLM must give, derived from ProjectAction.

    It is ProjectAction's own schema without the OpenEnv "metadata" field,
    with Assignment inlined and in the form OpenAI's strict structured
    outputs require: every object closed (additionalProperties false), every
    property required, no defaults. Generated from the model, so it follows
    any change to the action. Fields of optional mechanics that are off on
    ``env_cls`` (OPTIONAL_ACTION_FIELDS) are left out; by default, the
    shipped scenarios' rules, all of them are.
    """
    omitted = {"metadata"} | {
        name for name, flag in OPTIONAL_ACTION_FIELDS.items() if not getattr(env_cls, flag)
    }
    schema = ProjectAction.model_json_schema()
    defs = schema.pop("$defs", {})

    def clean(node: Any) -> Any:
        if isinstance(node, list):
            return [clean(v) for v in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            return clean(defs[node["$ref"].rsplit("/", 1)[-1]])
        out = {k: clean(v) for k, v in node.items() if k not in ("default", "title", "properties")}
        if "properties" in node:
            props = {
                name: clean(v) for name, v in node["properties"].items() if name not in omitted
            }
            out["properties"] = props
            out["additionalProperties"] = False
            out["required"] = list(props)
        return out

    result: Dict[str, Any] = clean(schema)
    return result


def response_format_param(
    kind: str, schema: Optional[Dict[str, Any]] = None
) -> Optional[Dict[str, Any]]:
    """
    The request's response_format for --response-format ``kind`` (None for "text").

    ``schema`` is the action schema to ask for (default: action_json_schema()).
    """
    if kind == "json_schema":
        return {
            "type": "json_schema",
            "json_schema": {
                "name": "project_action",
                "strict": True,
                "schema": schema if schema is not None else action_json_schema(),
            },
        }
    if kind == "json_object":
        return {"type": "json_object"}
    if kind == "text":
        return None
    raise ValueError(f"unknown response format {kind!r} (known: {', '.join(RESPONSE_FORMATS)})")


# Statuses with which endpoints reject a response_format they don't support
UNSUPPORTED_FORMAT_STATUSES = {400, 422}


def request_completion(
    client: OpenAI,
    messages: List[ChatCompletionMessageParam],
    config: LLMConfig,
    stats: Optional[EpisodeStats] = None,
    sleep: Callable[[float], None] = time.sleep,
    schema: Optional[Dict[str, Any]] = None,
) -> str:
    """
    The LLM's reply to ``messages``, retrying transient errors with backoff.

    Each attempt has config.timeout seconds. A retryable error (is_retryable)
    is retried up to config.max_retries times, waiting config.backoff(n)
    before retry n; the last error, or any other error, is raised.

    The request asks for config.response_format (structured output). If the
    endpoint rejects the request with a 400 or 422 while a response_format
    was sent, the format is assumed unsupported: config.response_format is
    switched to "text" for this and every later request (reported once on
    stderr as a [WARN] line), and the reply is parsed from plain text.
    ``schema`` is the action schema to ask for (default: action_json_schema()).
    """
    attempt = 0
    while True:
        kwargs: Dict[str, Any] = {}
        response_format = response_format_param(config.response_format, schema)
        if response_format is not None:
            kwargs["response_format"] = response_format
        try:
            completion = client.chat.completions.create(
                model=config.model,
                messages=messages,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                stream=False,
                timeout=config.timeout,
                **kwargs,
            )
            return (completion.choices[0].message.content or "").strip()
        except Exception as exc:
            if (
                response_format is not None
                and isinstance(exc, openai.APIStatusError)
                and exc.status_code in UNSUPPORTED_FORMAT_STATUSES
            ):
                print(
                    f"[WARN] the endpoint rejected response_format={config.response_format} "
                    f"({exc.status_code}: {exc}); asking for plain-text JSON from now on",
                    file=sys.stderr,
                    flush=True,
                )
                config.response_format = "text"
                continue
            if attempt >= config.max_retries or not is_retryable(exc):
                raise
            attempt += 1
            delay = config.backoff(attempt)
            if stats is not None:
                stats.retries += 1
            print(
                f"[RETRY] attempt {attempt + 1}/{config.max_retries + 1} in {delay:.1f}s "
                f"after {type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            sleep(delay)


class LLMActionError(RuntimeError):
    """The LLM gave no usable action and falling back to the heuristic is disabled."""


@dataclass
class EpisodeResult:
    """The outcome of one episode; error is set (and score 0) when it failed."""

    task_id: str
    score: float
    stats: EpisodeStats
    error: Optional[str] = None
    episode_return: float = 0.0  # sum of the step rewards received


class InProcessEnvClient:
    """
    The async interface of AdaptiveProjectManagerClient over an in-process environment.

    reset/step/close behave like the Docker/HTTP client's, but the
    environment runs in this process: no Docker, no server. It also offers
    get_project_state(), so an episode cut short by the step limit can be
    graded (grade_unfinished_episode).
    """

    def __init__(self) -> None:
        self.env = AdaptiveProjectManagerEnv()

    @staticmethod
    def _result(obs: ProjectObservation) -> StepResult[ProjectObservation]:
        return StepResult(observation=obs, reward=obs.reward, done=obs.done)

    async def reset(self, task_id: str) -> StepResult[ProjectObservation]:
        return self._result(self.env.reset(task_id=task_id))

    async def step(self, action: ProjectAction) -> StepResult[ProjectObservation]:
        return self._result(self.env.step(action))

    def get_project_state(self) -> ProjectState:
        return self.env.get_project_state()

    async def close(self) -> None:
        self.env.close()


class UngradableEpisodeError(RuntimeError):
    """The episode hit the step limit and its final state can't be fetched to grade it."""


async def grade_unfinished_episode(env, task_id: str) -> float:
    """
    Score an episode stopped by the step limit with the scenario's real grader.

    The grader needs the full ProjectState (budget spent, stakeholder
    satisfaction, ...), which observations don't carry. An in-process
    environment exposes it through get_project_state(); the Docker/HTTP client
    can't fetch it (the server's /state holds only the episode id and step
    count), so there the episode can't be scored and UngradableEpisodeError is
    raised. Every scenario ends by its own deadline (at most 22 days today),
    well inside the default step limit.
    """
    get_project_state = getattr(env, "get_project_state", None)
    if get_project_state is None:
        raise UngradableEpisodeError(
            f"task {task_id} did not finish within the step limit, and this environment "
            "client can't fetch the final project state to grade it; raise the step limit"
        )
    state = get_project_state()
    if inspect.isawaitable(state):
        state = await state
    # The environment picks the grader the same way (engine/observation.py).
    grader = GRADER_REGISTRY.get(state.task_id, GRADER_REGISTRY["easy"])
    return grader(state)


def build_user_prompt(
    day: int,
    days_remaining: int,
    budget_remaining: float,
    project_completion: float,
    average_burnout: float,
    tasks: List[TaskState],
    employees: List[EmployeeState],
    message: str,
    extra_context: str = "",
    risks: Optional[Sequence[RiskState]] = None,
    stakeholders: Optional[Sequence[StakeholderState]] = None,
) -> str:
    """
    The user prompt for one day: the project's state and today's events.

    extra_context (optional sections from build_prompt_extras) goes after the
    employees, before the closing instruction. risks, when given and not
    empty, are listed after the employees (run_task does so when an optional
    risk mechanic is on), and so are stakeholders (a scenario that defines
    several).
    """

    # Format tasks
    task_lines = []
    for t in tasks:
        status_char = {
            "todo": "[ ]",
            "in_progress": "[~]",
            "blocked": "[B]",
            "done": "[X]",
            "cancelled": "[C]",
            "deferred": "[D]",
            "dropped": "[-]",
        }.get(t.status, "[?]")
        deps = f" (depends on: {', '.join(t.dependencies)})" if t.dependencies else ""
        assigned = f" [assigned: {', '.join(t.assigned_employees)}]" if t.assigned_employees else ""
        mx = f" [exclusive_with: {t.mutually_exclusive_with}]" if t.mutually_exclusive_with else ""
        cost = f" [fixed_cost: ${t.fixed_cost:,.0f}]" if t.fixed_cost > 0 else ""
        deadline = f" | deadline=day {t.deadline_day}" if t.deadline_day is not None else ""
        quality = f" | quality={t.quality:.2f}" if t.quality is not None else ""
        task_lines.append(
            f"  {status_char} {t.id}: {t.name} | priority={t.priority} | skill={t.required_skill} | "
            f"effort_rem={t.remaining_effort:.1f} | critical={t.is_critical_path}{deadline}{quality}"
            f"{mx}{cost}{deps}{assigned}"
        )

    # Format employees
    emp_lines = []
    for e in employees:
        avail = "AVAILABLE" if e.available else "UNAVAILABLE"
        assigned = f" -> {e.assigned_task_id}" if e.assigned_task_id else " -> unassigned"
        levels = ""
        if e.skill_levels:
            shown = ", ".join(f"{k}: {v:.2f}" for k, v in sorted(e.skill_levels.items()))
            levels = f" | proficiency={{{shown}}}"
        emp_lines.append(
            f"  {avail} {e.id} ({e.name}): skills={e.skills}{levels} | burnout={e.burnout:.2f} | workload={e.workload:.1f}{assigned}"
        )
    # Proficiency levels are optional scenario data: explained only when shown
    if any(e.skill_levels for e in employees):
        emp_lines.insert(
            0,
            "  (proficiency: a skill's credit for a task, "
            f"{_pct(EXACT_MATCH)} exact or {_pct(RELATED_MATCH)} related, is multiplied by its "
            "level; a skill without a level is at 1.00)",
        )

    lines = [
        f"=== Day {day} / {day + days_remaining} ===",
        f"Days remaining: {days_remaining}",
        f"Budget remaining: ${budget_remaining:,.0f}",
        f"Project completion: {project_completion * 100:.1f}%",
        f"Average team burnout: {average_burnout:.2f}",
        "",
        f"Recent events: {message}",
        "",
        "TASKS:",
        *task_lines,
        "",
        "EMPLOYEES:",
        *emp_lines,
        "",
    ]
    if risks:
        lines += ["RISKS:", *(_risk_line(r, day) for r in risks), ""]
    if stakeholders:
        lines += ["STAKEHOLDERS:", *(_stakeholder_line(s) for s in stakeholders), ""]
    if extra_context:
        lines += [extra_context, ""]
    lines.append("Decide your action for today. Reply with JSON only.")
    return "\n".join(lines)


def _stakeholder_line(stakeholder: StakeholderState) -> str:
    """One stakeholder for the user prompt's STAKEHOLDERS section."""
    weights = ", ".join(
        f"{task_id}: {weight:g}"
        for task_id, weight in sorted(stakeholder.tasks.items(), key=lambda kv: (-kv[1], kv[0]))
    )
    return (
        f"  {stakeholder.id}: {stakeholder.name} | influence={stakeholder.influence:g} | "
        f"satisfaction={stakeholder.satisfaction:.2f} | cares about {{{weights}}}"
    )


def _risk_line(risk: RiskState, day: int) -> str:
    """One risk for the user prompt's RISKS section."""
    if risk.triggered:
        status = "happened"
    elif risk.trigger_day is not None and day >= risk.trigger_day:
        status = "did not happen"
    else:
        status = "pending"
    if risk.mitigated:
        status += ", mitigated"
    when = f"day {risk.trigger_day}" if risk.trigger_day is not None else "no set day"
    return (
        f"  {risk.id}: {risk.name} | {when} | probability={risk.probability:g} | "
        f"impact: {risk.impact} | {status}"
    )


# Optional user-prompt sections (plan #89), each behind its own flag so prompt
# variants can be compared (scripts/prompt_ablation.py).
PROMPT_FEATURES = ("dependency_graph", "critical_path", "events", "reward_breakdown")
EVENT_HISTORY_DAYS = 3  # days of messages the "events" section shows


@dataclass(frozen=True)
class PromptOptions:
    """Which optional sections the user prompt carries (all off: the baseline prompt)."""

    dependency_graph: bool = False  # what each open task unblocks, directly and downstream
    critical_path: bool = False  # the longest chain of remaining work vs. days left
    events: bool = False  # the messages of the last EVENT_HISTORY_DAYS days
    reward_breakdown: bool = False  # the previous step's reward, by component

    @classmethod
    def from_features(cls, features: Sequence[str]) -> "PromptOptions":
        """Options with the named features on ("all" turns every one on)."""
        names = set(PROMPT_FEATURES) if "all" in features else set(features)
        unknown = names - set(PROMPT_FEATURES)
        if unknown:
            raise ValueError(
                f"unknown prompt feature(s) {', '.join(sorted(unknown))} "
                f"(known: {', '.join(PROMPT_FEATURES)}, all)"
            )
        return cls(**{name: True for name in names})

    @property
    def features(self) -> List[str]:
        return [name for name in PROMPT_FEATURES if getattr(self, name)]

    @property
    def name(self) -> str:
        """A short label: the enabled features joined by "+", or "baseline"."""
        return "+".join(self.features) or "baseline"


def _open_tasks(tasks: Sequence[TaskState]) -> Dict[str, TaskState]:
    return {t.id: t for t in tasks if not t.is_resolved}


def dependency_graph_section(tasks: Sequence[TaskState]) -> str:
    """
    For each unresolved task that others wait on: what it unblocks.

    Lists the open tasks depending on it directly, and how many open tasks
    (with how much remaining effort) wait on it transitively.
    """
    open_tasks = _open_tasks(tasks)
    dependents: Dict[str, List[str]] = {}
    for t in open_tasks.values():
        for dep in t.dependencies:
            if dep in open_tasks:
                dependents.setdefault(dep, []).append(t.id)

    def downstream(task_id: str) -> List[str]:
        seen: List[str] = []
        stack = list(dependents.get(task_id, ()))
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.append(current)
            stack.extend(dependents.get(current, ()))
        return seen

    lines = ["DEPENDENCY GRAPH (open tasks that others wait on):"]
    rows = []
    for task_id in open_tasks:
        if task_id not in dependents:
            continue
        below = downstream(task_id)
        effort = sum(open_tasks[d].remaining_effort for d in below)
        rows.append((len(below), task_id, dependents[task_id], effort))
    if not rows:
        lines.append("  (no open task is waiting on another)")
    for count, task_id, direct, effort in sorted(rows, key=lambda r: (-r[0], r[1])):
        lines.append(
            f"  {task_id} unblocks {', '.join(direct)}; {count} task(s) and "
            f"{effort:.1f} effort downstream"
        )
    return "\n".join(lines)


def critical_path_section(tasks: Sequence[TaskState], days_remaining: int) -> str:
    """
    The longest chain of remaining work through the open tasks' dependencies.

    A chain's length is the sum of its tasks' remaining effort: the days it
    needs with one full-speed worker per task (more people shorten a task,
    at the coordination tax). Of two mutually exclusive alternatives that a
    task depends on, only the quicker one counts. Also the remaining effort
    on the scenario's critical-path tasks.
    """
    open_tasks = _open_tasks(tasks)
    finish: Dict[str, float] = {}
    previous: Dict[str, Optional[str]] = {}

    def length(task_id: str, visiting: frozenset = frozenset()) -> float:
        if task_id in finish:
            return finish[task_id]
        task = open_tasks[task_id]
        deps = [d for d in task.dependencies if d in open_tasks and d not in visiting]
        best, best_dep = 0.0, None
        for dep in deps:
            # Of two mutually exclusive alternatives, finishing either (the
            # quicker) clears both
            options = [dep]
            partner = open_tasks[dep].mutually_exclusive_with
            if partner in deps:
                options.append(partner)
            dep_length, dep = min((length(d, visiting | {task_id}), d) for d in options)
            if dep_length > best:
                best, best_dep = dep_length, dep
        finish[task_id] = best + task.remaining_effort
        previous[task_id] = best_dep
        return finish[task_id]

    lines = ["CRITICAL PATH:"]
    if not open_tasks:
        lines.append("  (no open tasks)")
        return "\n".join(lines)
    # Chains end at tasks no open task waits on
    waited_on = {d for t in open_tasks.values() for d in t.dependencies}
    ends = [t for t in open_tasks if t not in waited_on] or list(open_tasks)
    end = max(ends, key=lambda t: (length(t), t))
    chain: List[str] = []
    node: Optional[str] = end
    while node is not None:
        chain.append(node)
        node = previous.get(node)
    chain.reverse()
    total = finish[end]
    slack = days_remaining - total
    lines.append(
        f"  Longest remaining chain: {' -> '.join(chain)} = {total:.1f} effort-days "
        f"with one worker per task; {days_remaining} day(s) left "
        f"({'slack' if slack >= 0 else 'short by'} {abs(slack):.1f})"
    )
    critical = [t for t in open_tasks.values() if t.original_is_critical_path]
    lines.append(
        f"  Open critical-path tasks: {len(critical)} "
        f"({sum(t.remaining_effort for t in critical):.1f} effort remaining)"
    )
    return "\n".join(lines)


def events_section(history: Sequence[Tuple[int, str]]) -> str:
    """The messages of the last EVENT_HISTORY_DAYS days, oldest first."""
    lines = [f"EVENTS OF THE LAST {EVENT_HISTORY_DAYS} DAYS:"]
    for day, message in list(history)[-EVENT_HISTORY_DAYS:]:
        lines.append(f"  day {day}: {message}")
    return "\n".join(lines)


def reward_breakdown_section(observation: ProjectObservation) -> str:
    """The previous step's reward and its non-zero components ("" right after reset)."""
    # After reset (day 0) there is no previous step; its breakdown is all zeros
    if observation.day == 0 or not observation.reward_breakdown:
        return ""
    parts = [
        f"{name} {value:+.2f}" for name, value in observation.reward_breakdown.items() if value
    ]
    return (
        f"YESTERDAY'S REWARD: {observation.reward or 0.0:+.3f} "
        f"(raw {observation.raw_reward:+.2f}: {', '.join(parts) or 'all components 0'})"
    )


def build_prompt_extras(
    observation: ProjectObservation,
    options: PromptOptions,
    history: Sequence[Tuple[int, str]] = (),
) -> str:
    """
    The optional user-prompt sections ``options`` turns on, for ``observation``.

    ``history`` is (day, message) for every observation so far, the current
    one last; only the "events" section uses it.
    """
    sections = []
    if options.dependency_graph:
        sections.append(dependency_graph_section(observation.tasks))
    if options.critical_path:
        sections.append(critical_path_section(observation.tasks, observation.days_remaining))
    if options.events:
        sections.append(events_section(history or [(observation.day, observation.message)]))
    if options.reward_breakdown:
        sections.append(reward_breakdown_section(observation))
    return "\n\n".join(section for section in sections if section)


def parse_action_response(response: str) -> Optional[ProjectAction]:
    """
    The ProjectAction in an LLM reply, or None if there is no valid one.

    The reply should be exactly the JSON object of action_json_schema(), as
    structured output gives it. Plain-text replies (--response-format text,
    or an endpoint without structured output) may wrap it in prose or a code
    fence, so if the whole reply isn't JSON the text from the first "{" to
    the last "}" is tried instead. The object is validated by ProjectAction
    itself: unknown keys, a missing employee_id or task_id, wrong types or
    an unknown contingency_action make the reply invalid (a parse error);
    reprioritized_tasks and contingency_action may be left out.
    """
    response = response.strip()
    try:
        data = json.loads(response)
    except ValueError:
        start_idx = response.find("{")
        end_idx = response.rfind("}")
        if start_idx == -1 or end_idx <= start_idx:
            return None
        try:
            data = json.loads(response[start_idx : end_idx + 1])
        except ValueError:
            return None
    if not isinstance(data, dict) or "metadata" in data:
        return None
    try:
        return ProjectAction.model_validate(data)
    # pydantic's ValidationError is a ValueError
    except ValueError:
        return None


def get_heuristic_action(
    tasks: List[TaskState],
    employees: List[EmployeeState],
    day: int,
    days_remaining: int,
    average_burnout: float,
) -> ProjectAction:
    """The heuristic policy's action (kept for compatibility; see apm_env.policies)."""
    return heuristic_action(
        tasks=tasks,
        employees=employees,
        day=day,
        days_remaining=days_remaining,
        average_burnout=average_burnout,
    )


def get_model_action(
    client: OpenAI,
    day: int,
    days_remaining: int,
    budget_remaining: float,
    project_completion: float,
    average_burnout: float,
    tasks: List[TaskState],
    employees: List[EmployeeState],
    message: str,
    stats: Optional[EpisodeStats] = None,
    allow_fallback: bool = True,
    config: Optional[LLMConfig] = None,
    extra_context: str = "",
    system_prompt: str = SYSTEM_PROMPT,
    action_schema: Optional[Dict[str, Any]] = None,
    risks: Optional[List[RiskState]] = None,
    stakeholders: Optional[List[StakeholderState]] = None,
) -> ProjectAction:
    """
    Get the day's action from the LLM.

    extra_context is added to the user prompt (see build_prompt_extras).
    system_prompt and action_schema default to SYSTEM_PROMPT and
    action_json_schema() (the shipped scenarios' rules); risks and
    stakeholders, when given, are listed in the user prompt.

    Transient request errors are retried (request_completion). When the call
    still fails or the reply is not a valid action, fall back to the
    heuristic policy and count it in ``stats`` (api_errors or parse_errors);
    with ``allow_fallback=False`` raise LLMActionError instead.
    """
    if stats is None:
        stats = EpisodeStats()
    if config is None:
        config = LLMConfig()

    user_prompt = build_user_prompt(
        day=day,
        days_remaining=days_remaining,
        budget_remaining=budget_remaining,
        project_completion=project_completion,
        average_burnout=average_burnout,
        tasks=tasks,
        employees=employees,
        message=message,
        extra_context=extra_context,
        risks=risks,
        stakeholders=stakeholders,
    )

    messages: List[ChatCompletionMessageParam] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    try:
        response = request_completion(client, messages, config, stats, schema=action_schema)
    except Exception as exc:
        stats.api_errors += 1
        if not allow_fallback:
            raise LLMActionError(f"day {day}: LLM call failed: {exc!r}") from exc
    else:
        action = parse_action_response(response)
        if action is not None:
            stats.llm_actions += 1
            return action
        stats.parse_errors += 1
        if not allow_fallback:
            raise LLMActionError(f"day {day}: LLM reply is not a valid action: {response[:200]!r}")

    return get_heuristic_action(
        tasks=tasks,
        employees=employees,
        day=day,
        days_remaining=days_remaining,
        average_burnout=average_burnout,
    )


def ceo_email(obs: ProjectObservation) -> str:
    """The CEO's post-mortem on an episode's last observation (printed with --verbose)."""
    burnout = obs.average_burnout
    budget = obs.budget_remaining
    completion = obs.project_completion
    if completion >= 0.99 and burnout < 0.5 and budget > 0:
        return "Brilliant work. You delivered the project, kept the team sane, and stayed under budget. I'm promoting you."
    if completion >= 0.99 and burnout >= 0.8:
        return "The product shipped, but half the engineering team just quit because of 90% burnout. We cannot sustain this management style."
    if completion < 0.5:
        return "Utter failure. You barely finished half the project. We are losing the client."
    if budget < 0:
        return "You delivered it, but you completely blew past the budget. Finance is furious."
    return "The project finished with acceptable margins, but there's room for improvement in your resource allocation."


async def run_task(
    client: OpenAI,
    env,
    task_id: str,
    allow_fallback: bool = True,
    max_steps: int = MAX_STEPS,
    trajectory_dir: Optional[Path] = None,
    config: Optional[LLMConfig] = None,
    prompt_options: Optional[PromptOptions] = None,
    verbose: bool = False,
) -> EpisodeResult:
    """
    Run a single task and return its result.

    Errors are caught, printed as an [ERROR] line and returned in
    EpisodeResult.error with a score of 0. An episode still running after
    max_steps is scored by the scenario's grader on its last state (see
    grade_unfinished_episode). With trajectory_dir, the episode is also
    written there as JSONL; a failed episode's file has no "end" record.
    prompt_options picks the optional user-prompt sections (default: none).
    With verbose, the CEO's post-mortem email is printed on stderr at the
    end (stdout carries only the structured log lines).
    """

    if config is None:
        config = LLMConfig()
    if prompt_options is None:
        prompt_options = PromptOptions()
    # The trajectory's policy name and file name carry a non-baseline variant
    variant = "" if prompt_options.name == "baseline" else prompt_options.name
    policy_name = f"llm:{config.model}" + (f":{variant}" if variant else "")

    log_start(task=task_id)

    final_score = 0.0
    stats = EpisodeStats()
    error: Optional[str] = None
    trajectory: Optional[TrajectoryWriter] = None
    if trajectory_dir is not None:
        trajectory = TrajectoryWriter(
            trajectory_dir / trajectory_filename("llm", config.model, variant or None, task_id)
        )
    history: List[Tuple[int, str]] = []
    episode_return = 0.0

    try:
        result = await env.reset(task_id=task_id)
        obs = result.observation
        # In process, the prompt can follow the scenario's own sim_config
        # (optional mechanics it turns on); over HTTP the shipped rules apply.
        system_prompt = SYSTEM_PROMPT
        action_schema: Optional[Dict[str, Any]] = None
        show_risks = False
        if isinstance(env, InProcessEnvClient):
            system_prompt = build_system_prompt(env.env)
            action_schema = action_json_schema(env.env)
            show_risks = bool(env.env.STOCHASTIC_RISKS or env.env.RISK_MITIGATION)
        if trajectory is not None:
            trajectory.start(task_id, policy=policy_name, seed=None, observation=obs)
        history.append((obs.day, obs.message))

        for step in range(1, max_steps + 1):
            if result.done:
                break

            # Get action from LLM or heuristic
            fallbacks_before = stats.fallbacks
            action = get_model_action(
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
                allow_fallback=allow_fallback,
                config=config,
                extra_context=build_prompt_extras(obs, prompt_options, history),
                system_prompt=system_prompt,
                action_schema=action_schema,
                risks=obs.risks if show_risks else None,
                stakeholders=obs.stakeholders,
            )

            # Execute action
            result = await env.step(action)
            stats.steps += 1
            if trajectory is not None:
                trajectory.step(
                    obs,
                    action,
                    result.observation,
                    info={"fallback": stats.fallbacks > fallbacks_before},
                )
            obs = result.observation
            reward = result.reward or 0.0
            episode_return += reward
            history.append((obs.day, obs.message))

            # Log step
            action_dict = {
                "assignments": [{"e": a.employee_id, "t": a.task_id} for a in action.assignments],
                "contingency": action.contingency_action,
            }
            log_step(day=obs.day, action=action_dict, reward=reward)

            if result.done:
                # Get final score - try direct field first, then metadata fallback
                final_score = (
                    obs.final_score
                    if obs.final_score is not None
                    else obs.metadata.get("final_score", 0.0)
                )
                break

        if not result.done:
            final_score = await grade_unfinished_episode(env, task_id)
            print(
                f"[WARN] task={task_id} stopped after {max_steps} steps without finishing; "
                f"scored the day-{obs.day} state with the {task_id} grader",
                flush=True,
            )
        if trajectory is not None:
            trajectory.end(obs, final_score)

    except Exception as e:
        error = f"{type(e).__name__}: {e}"
        print(f"[ERROR] task={task_id} {error}", flush=True)
        final_score = 0.0
    finally:
        if trajectory is not None:
            trajectory.close()

    # The CEO's post-mortem email: flavour text, on stderr and only on request
    if verbose and "obs" in locals() and obs is not None:
        print(
            f"\n=== NEW MESSAGE FROM CEO ===\n{ceo_email(obs)}\n==============================\n",
            file=sys.stderr,
            flush=True,
        )

    log_stats(task=task_id, stats=stats)
    log_end(task=task_id, score=final_score)
    return EpisodeResult(
        task_id=task_id,
        score=final_score,
        stats=stats,
        error=error,
        episode_return=episode_return,
    )


async def run_tasks(
    client: OpenAI,
    env,
    tasks: List[str],
    allow_fallback: bool = True,
    keep_going: bool = False,
    max_steps: int = MAX_STEPS,
    trajectory_dir: Optional[Path] = None,
    config: Optional[LLMConfig] = None,
    prompt_options: Optional[PromptOptions] = None,
    verbose: bool = False,
) -> int:
    """
    Run each task in turn, print a [SUMMARY] line and return the exit status.

    A failed episode stops the run with status 1, unless keep_going: then it
    counts as a score of 0 and the run goes on (status 0).
    """
    results: List[EpisodeResult] = []
    for task_id in tasks:
        result = await run_task(
            client,
            env,
            task_id,
            allow_fallback=allow_fallback,
            max_steps=max_steps,
            trajectory_dir=trajectory_dir,
            config=config,
            prompt_options=prompt_options,
            verbose=verbose,
        )
        results.append(result)
        if result.error is not None and not keep_going:
            break

    errors = sum(1 for r in results if r.error is not None)
    avg_score = sum(r.score for r in results) / len(results) if results else 0.0
    print(f"[SUMMARY] average_score={avg_score:.2f} errors={errors}", flush=True)
    if errors and not keep_going:
        failed = next(r for r in results if r.error is not None)
        print(
            f"error: task {failed.task_id} failed ({failed.error}); "
            "pass --keep-going to score failed episodes 0 and continue",
            file=sys.stderr,
        )
        return 1
    return 0


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--model", default=MODEL_NAME, help=f"Model id (default: $MODEL_NAME or {MODEL_NAME})"
    )
    parser.add_argument(
        "--base-url",
        default=API_BASE_URL,
        help=f"OpenAI-compatible endpoint (default: $API_BASE_URL or {API_BASE_URL})",
    )
    parser.add_argument(
        "--temperature", type=float, default=TEMPERATURE, help=f"(default: {TEMPERATURE})"
    )
    parser.add_argument(
        "--max-tokens", type=int, default=MAX_TOKENS, help=f"(default: {MAX_TOKENS})"
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=REQUEST_TIMEOUT,
        help=f"Seconds per LLM request (default: {REQUEST_TIMEOUT:g})",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=MAX_RETRIES,
        help=f"Retries of a transient LLM error, with exponential backoff (default: {MAX_RETRIES})",
    )
    parser.add_argument(
        "--response-format",
        choices=RESPONSE_FORMATS,
        default=RESPONSE_FORMAT,
        help=f"How replies are constrained to the action schema (default: {RESPONSE_FORMAT})",
    )
    parser.add_argument(
        "--prompt-features",
        nargs="+",
        default=[],
        choices=[*PROMPT_FEATURES, "all"],
        metavar="FEATURE",
        help=(
            "Optional user-prompt sections: "
            f"{', '.join(PROMPT_FEATURES)} or all (default: none, the baseline prompt)"
        ),
    )
    where = parser.add_mutually_exclusive_group()
    where.add_argument(
        "--in-process",
        dest="environment",
        action="store_const",
        const="in-process",
        help="Run the environment in this process (no Docker); the default without an image",
    )
    where.add_argument(
        "--docker",
        dest="environment",
        action="store_const",
        const="docker",
        help=(
            "Run the environment in the Docker image $LOCAL_IMAGE_NAME / $IMAGE_NAME "
            f"(default {DEFAULT_IMAGE}); the default when one of them is set"
        ),
    )
    parser.add_argument(
        "--tasks", nargs="+", default=TASKS, help=f"Scenarios to run (default: {' '.join(TASKS)})"
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=MAX_STEPS,
        help=f"Steps per episode before it is cut short and graded (default: {MAX_STEPS})",
    )
    parser.add_argument(
        "--no-fallback",
        action="store_true",
        help="Fail the episode instead of playing the heuristic when the LLM gives no usable action",
    )
    parser.add_argument(
        "--keep-going",
        action="store_true",
        help="Score a failed episode 0 and continue with the next task (exit status 0)",
    )
    parser.add_argument(
        "--trajectories",
        type=Path,
        metavar="DIR",
        help="Also write each episode to DIR as JSONL (docs/TRAJECTORIES.md)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Also print the CEO's post-mortem email after each episode (on stderr)",
    )
    args = parser.parse_args(argv)
    if args.max_steps < 1:
        parser.error("--max-steps must be at least 1")
    if args.retries < 0:
        parser.error("--retries can't be negative")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    return args


def environment_mode(args: argparse.Namespace) -> str:
    """
    "docker" or "in-process": where the environment runs.

    --docker and --in-process decide; without either, an image set in
    LOCAL_IMAGE_NAME or IMAGE_NAME means Docker (the OpenEnv submission
    setup) and no image means in-process.
    """
    if args.environment is not None:
        return str(args.environment)
    return "docker" if IMAGE_FROM_ENV else "in-process"


async def main(argv: Optional[List[str]] = None) -> int:
    """Main inference loop over all tasks; returns the exit status."""

    args = parse_args(argv)
    config = LLMConfig(
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        max_retries=args.retries,
        response_format=args.response_format,
    )
    # Retries are done by request_completion (counted and reported), so the
    # SDK's own retries are switched off.
    try:
        client = OpenAI(
            base_url=args.base_url, api_key=API_KEY, timeout=args.timeout, max_retries=0
        )
    except openai.OpenAIError as exc:
        print(
            f"[ERROR] cannot create the LLM client: {exc}\n"
            "Set an API key in HF_TOKEN, API_KEY or OPENAI_API_KEY (environment or .env file), "
            "and optionally API_BASE_URL and MODEL_NAME.\n"
            "To run without an LLM, use the built-in heuristic policy: "
            "python scripts/evaluate.py",
            file=sys.stderr,
            flush=True,
        )
        return 2

    mode = environment_mode(args)
    env: Union[AdaptiveProjectManagerClient, InProcessEnvClient]
    if mode == "docker":
        print(f"[INFO] environment: Docker image {IMAGE_NAME}", file=sys.stderr, flush=True)
        env = await AdaptiveProjectManagerClient.from_docker_image(IMAGE_NAME)
    else:
        print("[INFO] environment: in-process", file=sys.stderr, flush=True)
        env = InProcessEnvClient()

    try:
        return await run_tasks(
            client,
            env,
            args.tasks,
            allow_fallback=not args.no_fallback,
            keep_going=args.keep_going,
            max_steps=args.max_steps,
            trajectory_dir=args.trajectories,
            config=config,
            prompt_options=PromptOptions.from_features(args.prompt_features),
            verbose=args.verbose,
        )
    finally:
        try:
            await env.close()
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1:])))
