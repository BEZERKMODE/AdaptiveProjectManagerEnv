"""
Shared harness for evaluating LLM agents in-process (no Docker, no server).

Used by scripts/prompt_ablation.py (prompt variants x scenarios) and
scripts/benchmark.py (models x scenarios). Each episode is played by
inference.run_task against inference.InProcessEnvClient, so it is exactly the
LLM baseline's loop: same prompts, structured output, retries and fallback
accounting. Results are summarised like scripts/evaluate.py's (mean,
standard deviation, min and max of the final score per label and scenario)
plus the LLM-specific counts (fallbacks, parse and API errors).

DryRunClient stands in for an OpenAI-compatible endpoint when there is none
(--dry-run, and the tests): it answers every request with the no-op action,
so the pipeline runs end to end without a network or an API key. Its scores
are those of doing nothing and say nothing about any model.
"""

import asyncio
import contextlib
import csv
import io
import json
import statistics
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import inference  # noqa: E402
from apm_env.graders import SCORING_VERSION  # noqa: E402
from apm_env.server.info import package_version  # noqa: E402

DEFAULT_SCENARIOS = ("easy", "medium", "hard")

NOOP_REPLY = json.dumps(
    {"assignments": [], "reprioritized_tasks": [], "contingency_action": "none"}
)


class DryRunClient:
    """Duck-types openai.OpenAI without any network: every reply is NOOP_REPLY."""

    def __init__(self, reply: str = NOOP_REPLY) -> None:
        self.reply = reply
        self.calls: List[Dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        message = SimpleNamespace(content=self.reply)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class MeteredClient:
    """Wraps a client and counts its requests and the characters of their prompts."""

    def __init__(self, client: Any) -> None:
        self._client = client
        self.requests = 0
        self.prompt_chars = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> Any:
        self.requests += 1
        self.prompt_chars += sum(len(str(m.get("content", ""))) for m in kwargs["messages"])
        return self._client.chat.completions.create(**kwargs)


def make_client(base_url: str, api_key: Optional[str], timeout: float, dry_run: bool) -> Any:
    """An OpenAI client for ``base_url``, or a DryRunClient with ``dry_run``."""
    if dry_run:
        return DryRunClient()
    # Retries are done by inference.request_completion (counted), not the SDK.
    return inference.OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0)


@dataclass
class LLMEpisode:
    """One LLM episode's outcome, flattened for JSON and CSV."""

    label: str  # what is being compared: a prompt variant or a model
    scenario: str
    repeat: int
    score: float
    steps: int
    episode_return: float
    llm_actions: int
    fallbacks: int
    api_errors: int
    parse_errors: int
    retries: int
    prompt_chars_mean: float  # characters per request (system + user prompt)
    error: Optional[str]


def run_llm_episodes(
    client: Any,
    label: str,
    scenarios: Sequence[str],
    repeats: int = 1,
    config: Optional[inference.LLMConfig] = None,
    prompt_options: Optional[inference.PromptOptions] = None,
    allow_fallback: bool = True,
    max_steps: int = inference.MAX_STEPS,
    trajectory_dir: Optional[Path] = None,
    quiet: bool = True,
) -> List[LLMEpisode]:
    """
    Play every scenario ``repeats`` times with the LLM behind ``client``.

    A failed episode (an environment error, or an LLM failure without
    fallback) is recorded with its error and a score of 0, and the run goes
    on. With ``quiet`` the episodes' [START]/[STEP]/... lines are dropped;
    with ``trajectory_dir`` each episode is also written there as JSONL (in
    repeat<N>/ subdirectories when repeats > 1).
    """
    config = config or inference.LLMConfig()
    episodes = []
    for scenario in scenarios:
        for repeat in range(repeats):
            metered = MeteredClient(client)
            traj = trajectory_dir
            if traj is not None and repeats > 1:
                traj = traj / f"repeat{repeat}"
            output = (
                contextlib.redirect_stdout(io.StringIO()) if quiet else contextlib.nullcontext()
            )
            with output:
                result = asyncio.run(
                    inference.run_task(
                        metered,
                        inference.InProcessEnvClient(),
                        scenario,
                        allow_fallback=allow_fallback,
                        max_steps=max_steps,
                        trajectory_dir=traj,
                        config=config,
                        prompt_options=prompt_options,
                    )
                )
            stats = result.stats
            episodes.append(
                LLMEpisode(
                    label=label,
                    scenario=scenario,
                    repeat=repeat,
                    score=result.score,
                    steps=stats.steps,
                    episode_return=result.episode_return,
                    llm_actions=stats.llm_actions,
                    fallbacks=stats.fallbacks,
                    api_errors=stats.api_errors,
                    parse_errors=stats.parse_errors,
                    retries=stats.retries,
                    prompt_chars_mean=(
                        metered.prompt_chars / metered.requests if metered.requests else 0.0
                    ),
                    error=result.error,
                )
            )
    return episodes


SUMMARY_FIELDS = (
    "label",
    "scenario",
    "episodes",
    "score_mean",
    "score_std",
    "score_min",
    "score_max",
    "steps_mean",
    "return_mean",
    "llm_actions",
    "fallbacks",
    "api_errors",
    "parse_errors",
    "retries",
    "errors",
    "prompt_chars_mean",
)


def summarize(episodes: Sequence[LLMEpisode]) -> List[Dict[str, Any]]:
    """One row per (label, scenario), in the order first seen; counts are totals."""
    groups: Dict[tuple, List[LLMEpisode]] = {}
    for ep in episodes:
        groups.setdefault((ep.label, ep.scenario), []).append(ep)
    rows = []
    for (label, scenario), group in groups.items():
        scores = [ep.score for ep in group]
        rows.append(
            {
                "label": label,
                "scenario": scenario,
                "episodes": len(group),
                "score_mean": statistics.fmean(scores),
                # Sample standard deviation; 0 for a single episode.
                "score_std": statistics.stdev(scores) if len(scores) > 1 else 0.0,
                "score_min": min(scores),
                "score_max": max(scores),
                "steps_mean": statistics.fmean(ep.steps for ep in group),
                "return_mean": statistics.fmean(ep.episode_return for ep in group),
                "llm_actions": sum(ep.llm_actions for ep in group),
                "fallbacks": sum(ep.fallbacks for ep in group),
                "api_errors": sum(ep.api_errors for ep in group),
                "parse_errors": sum(ep.parse_errors for ep in group),
                "retries": sum(ep.retries for ep in group),
                "errors": sum(1 for ep in group if ep.error is not None),
                "prompt_chars_mean": statistics.fmean(ep.prompt_chars_mean for ep in group),
            }
        )
    return rows


def base_meta(**extra: Any) -> Dict[str, Any]:
    """Metadata every results file carries: versions and the time of the run."""
    return {
        "scoring_version": SCORING_VERSION,
        "package_version": package_version(),
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        **extra,
    }


def write_results(
    output_dir: Path,
    episodes: Sequence[LLMEpisode],
    summary: Sequence[Dict[str, Any]],
    meta: Dict[str, Any],
) -> None:
    """results.json (meta, summary, episodes) and results.csv (the summary)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": meta,
        "summary": list(summary),
        "episodes": [asdict(ep) for ep in episodes],
    }
    (output_dir / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    with (output_dir / "results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summary)
