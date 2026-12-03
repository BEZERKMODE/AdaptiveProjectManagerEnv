"""
Multi-model benchmark: run LLM agents and the built-in policies on every
scenario and generate the leaderboard (docs/LEADERBOARD.md).

The models come from a YAML config file (see scripts/benchmark.example.yaml):
any number of OpenAI-compatible endpoints, each with its model id, the
environment variable holding its API key, and optional settings
(temperature, max_tokens, response_format, prompt_features, repeats). Each
model plays every scenario in-process through the same loop as inference.py
(scripts/llm_eval.py); the built-in policies (heuristic, random, idle) are
run by scripts/evaluate.py, the random policy over seeds 0..--seeds-1.

The built-in policies are also run on the expert generator preset
(generated_expert, plan #112) over EXPERT_PROJECTS held-out projects (the
first seeds of the test split); the leaderboard lists them in a separate
table, outside the main table and its mean.

The leaderboard's rows live in docs/leaderboard.json; a run replaces the
rows it produced (by label) and keeps the others, so models can be added one
run at a time. Rows scored under another SCORING_VERSION are dropped:
scores are only comparable within one version.

Usage (from the repository root):
    python scripts/benchmark.py --baselines-only               # built-in policies only, no key needed
    python scripts/benchmark.py --config benchmark.yaml        # the models in the config, plus baselines
    python scripts/benchmark.py --config benchmark.yaml --dry-run
        # no endpoints (no-op replies); writes to outputs/benchmark/, never docs/

Outputs:
    --output-dir (default outputs/benchmark/): results.json and results.csv
    --leaderboard (default docs/LEADERBOARD.md) and leaderboard.json next to it
"""

import argparse
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import inference  # noqa: E402
from apm_env.graders import SCORING_VERSION  # noqa: E402
from apm_env.tasks import SHIPPED_SCENARIOS  # noqa: E402
from apm_env.tasks.splits import split_seeds  # noqa: E402
from scripts import evaluate  # noqa: E402
from scripts.llm_eval import (  # noqa: E402
    LLMEpisode,
    base_meta,
    make_client,
    run_llm_episodes,
    summarize,
    write_results,
)

DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "benchmark"
DEFAULT_LEADERBOARD = REPO_ROOT / "docs" / "LEADERBOARD.md"
BASELINE_POLICIES = ("heuristic", "random", "idle")
# The expert table: the expert generator preset on the first held-out projects
EXPERT_SCENARIOS = ("generated_expert",)
EXPERT_SPLIT = "test"
EXPERT_PROJECTS = 20

# Keys a model entry may set, with the defaults used when neither the entry
# nor the config's "defaults" sets them.
MODEL_DEFAULTS: Dict[str, Any] = {
    "base_url": inference.API_BASE_URL,
    "api_key_env": "HF_TOKEN",
    "temperature": 0.0,
    "max_tokens": inference.MAX_TOKENS,
    "timeout": inference.REQUEST_TIMEOUT,
    "retries": inference.MAX_RETRIES,
    "response_format": inference.RESPONSE_FORMAT,
    "prompt_features": [],
    "repeats": 1,
}


class ConfigError(ValueError):
    """The benchmark config file is invalid."""


def load_config(path: Path) -> List[Dict[str, Any]]:
    """
    The model entries of a config file, each completed with the defaults.

    Every entry needs "model" (the model id); "name" (the leaderboard label)
    defaults to it. Other keys: see MODEL_DEFAULTS.
    """
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected a mapping with a 'models' list")
    defaults = {**MODEL_DEFAULTS, **(data.get("defaults") or {})}
    unknown = set(defaults) - set(MODEL_DEFAULTS)
    if unknown:
        raise ConfigError(f"{path}: unknown default(s) {', '.join(sorted(unknown))}")
    models = []
    for i, entry in enumerate(data.get("models") or []):
        if not isinstance(entry, dict) or not entry.get("model"):
            raise ConfigError(f"{path}: models[{i}] needs a 'model'")
        unknown = set(entry) - set(MODEL_DEFAULTS) - {"name", "model"}
        if unknown:
            raise ConfigError(
                f"{path}: models[{i}] has unknown key(s) {', '.join(sorted(unknown))}"
            )
        model = {**defaults, **entry}
        model.setdefault("name", model["model"])
        if model["response_format"] not in inference.RESPONSE_FORMATS:
            raise ConfigError(f"{path}: models[{i}] has an unknown response_format")
        try:
            inference.PromptOptions.from_features(model["prompt_features"])
        except ValueError as exc:
            raise ConfigError(f"{path}: models[{i}]: {exc}") from None
        if int(model["repeats"]) < 1:
            raise ConfigError(f"{path}: models[{i}] needs repeats >= 1")
        models.append(model)
    names = [m["name"] for m in models]
    if len(set(names)) != len(names):
        raise ConfigError(f"{path}: model names must be unique")
    return models


def run_model(
    model: Dict[str, Any], scenarios: Sequence[str], dry_run: bool, quiet: bool = True
) -> List[LLMEpisode]:
    """Every scenario, model["repeats"] times, with one model entry of the config."""
    api_key = os.getenv(model["api_key_env"]) if model["api_key_env"] else None
    client = make_client(model["base_url"], api_key, float(model["timeout"]), dry_run)
    config = inference.LLMConfig(
        model=model["model"],
        temperature=float(model["temperature"]),
        max_tokens=int(model["max_tokens"]),
        timeout=float(model["timeout"]),
        max_retries=int(model["retries"]),
        response_format=model["response_format"],
    )
    return run_llm_episodes(
        client,
        model["name"],
        scenarios,
        repeats=int(model["repeats"]),
        config=config,
        prompt_options=inference.PromptOptions.from_features(model["prompt_features"]),
        quiet=quiet,
    )


def _cell(row: Dict[str, Any]) -> Dict[str, Any]:
    return {"mean": row["score_mean"], "std": row["score_std"], "episodes": row["episodes"]}


def llm_rows(
    models: Sequence[Dict[str, Any]],
    episodes: Sequence[LLMEpisode],
    date: str,
    dry_run: bool,
) -> List[Dict[str, Any]]:
    """Leaderboard rows for the models, from their episodes."""
    summary = summarize(episodes)
    rows = []
    for model in models:
        mine = [ep for ep in episodes if ep.label == model["name"]]
        scores = {r["scenario"]: _cell(r) for r in summary if r["label"] == model["name"]}
        settings = (
            f"model `{model['model']}`, temperature {model['temperature']}, "
            f"response_format {model['response_format']}, prompt features "
            f"{', '.join(model['prompt_features']) or 'none'}, {model['repeats']} episode(s) "
            "per scenario"
        )
        rows.append(
            {
                "label": model["name"] + (" (dry run)" if dry_run else ""),
                "kind": "llm",
                "scores": scores,
                "fallbacks": sum(ep.fallbacks for ep in mine),
                "steps": sum(ep.steps for ep in mine),
                "errors": sum(1 for ep in mine if ep.error is not None),
                "scoring_version": SCORING_VERSION,
                "date": date,
                "settings": settings,
            }
        )
    return rows


def baseline_rows(
    policies: Sequence[str],
    scenarios: Sequence[str],
    seeds: int,
    date: str,
    scenario_seeds: Optional[Sequence[int]] = None,
):
    """
    Leaderboard rows for the built-in policies (scripts/evaluate.py).

    With ``scenario_seeds`` (generated scenarios), each policy plays one
    episode per generated project, a stochastic one seeded with its seed.
    """
    summary = evaluate.summarize(
        evaluate.evaluate(policies, scenarios, seeds, scenario_seeds=scenario_seeds)
    )
    rows = []
    for policy in policies:
        mine = [r for r in summary if r["policy"] == policy]
        seeds_text = mine[0]["seeds"] if mine else ""
        if scenario_seeds is not None:
            projects = mine[0]["scenario_seeds"] if mine else ""
            settings = f"mean over {len(scenario_seeds)} generated projects (seeds {projects})"
        elif seeds_text == "deterministic":
            settings = "deterministic, one episode per scenario"
        else:
            settings = f"mean over seeds {seeds_text}"
        rows.append(
            {
                "label": policy,
                "kind": "baseline",
                "scores": {
                    r["scenario"]: {
                        "mean": r["score_mean"],
                        "std": r["score_std"],
                        "episodes": r["episodes"],
                    }
                    for r in mine
                },
                "fallbacks": None,
                "steps": None,
                "errors": 0,
                "scoring_version": SCORING_VERSION,
                "date": date,
                "settings": settings,
            }
        )
    return rows


def merge_rows(
    old: Sequence[Dict[str, Any]], new: Sequence[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """The new rows, plus the old ones with other labels and the current scoring version."""
    labels = {row["label"] for row in new}
    kept = []
    for row in old:
        if row["label"] in labels:
            continue
        if str(row.get("scoring_version")) != str(SCORING_VERSION):
            print(
                f"[WARN] dropping leaderboard row {row['label']!r}: scored under "
                f"SCORING_VERSION {row.get('scoring_version')}, not {SCORING_VERSION}",
                file=sys.stderr,
            )
            continue
        kept.append(row)
    return [*kept, *new]


def row_mean(row: Dict[str, Any], scenarios: Sequence[str]) -> Optional[float]:
    """Mean score over ``scenarios``; None unless the row has all of them."""
    if not all(s in row["scores"] for s in scenarios):
        return None
    return statistics.fmean(row["scores"][s]["mean"] for s in scenarios)


def _score_text(cell: Optional[Dict[str, Any]]) -> str:
    if cell is None:
        return "-"
    if cell["episodes"] > 1:
        return f"{cell['mean']:.3f} ± {cell['std']:.3f}"
    return f"{cell['mean']:.3f}"


def expert_block(policies: Sequence[str], seeds: int, date: str) -> Dict[str, Any]:
    """The expert table's data: the built-in policies on the expert preset's held-out projects."""
    projects = split_seeds(EXPERT_SPLIT, EXPERT_PROJECTS)
    return {
        "scenarios": list(EXPERT_SCENARIOS),
        "split": EXPERT_SPLIT,
        "projects": EXPERT_PROJECTS,
        "rows": baseline_rows(policies, EXPERT_SCENARIOS, seeds, date, scenario_seeds=projects),
    }


def _render_expert(expert: Dict[str, Any]) -> List[str]:
    scenarios = expert["scenarios"]
    names = " | ".join(f"`{s}`" for s in scenarios)
    lines = [
        "## Expert",
        "",
        "The expert generator preset (`generated_expert`, harder than `generated_hard` on "
        "every knob; see the README's Curriculum section), on the first "
        f"{expert['projects']} projects of the held-out {expert['split']} split. A "
        "separate table: it is not part of the main table or its mean.",
        "",
        f"| Agent | Type | {names} | SCORING_VERSION | Date |",
        "|---|---|" + "---:|" * len(scenarios) + ":---:|---|",
    ]
    ordered = sorted(expert["rows"], key=lambda r: -(row_mean(r, scenarios) or -1.0))
    for row in ordered:
        cells = " | ".join(_score_text(row["scores"].get(s)) for s in scenarios)
        lines.append(
            f"| {row['label']} | {'LLM' if row['kind'] == 'llm' else 'baseline'} | {cells} | "
            f"{row['scoring_version']} | {row.get('date', '')} |"
        )
    return lines + [""]


def render_leaderboard(
    rows: Sequence[Dict[str, Any]],
    scenarios: Sequence[str],
    expert: Optional[Dict[str, Any]] = None,
) -> str:
    """docs/LEADERBOARD.md for ``rows``, best mean score first (and the expert table, if any)."""
    ordered = sorted(rows, key=lambda r: -(row_mean(r, scenarios) or -1.0))
    names = " | ".join(s.replace("_", " ").capitalize() for s in scenarios)
    lines = [
        "# Leaderboard",
        "",
        "<!-- Generated by scripts/benchmark.py; edit the config and re-run instead of"
        " editing this file. -->",
        "",
        "Final scores (0 to 1) on the shipped scenarios, from `scripts/benchmark.py`. "
        "Every row was scored under the same `SCORING_VERSION`; scores from other "
        "versions are not comparable and are not listed. A score with `±` is the mean "
        "and sample standard deviation over several episodes.",
        "",
        f"| Rank | Agent | Type | {names} | Mean | Fallbacks | SCORING_VERSION | Date |",
        "|---:|---|---|" + "---:|" * len(scenarios) + "---:|---:|:---:|---|",
    ]
    for rank, row in enumerate(ordered, 1):
        mean = row_mean(row, scenarios)
        if row["kind"] == "llm":
            steps = row.get("steps") or 0
            share = f" ({(row.get('fallbacks') or 0) / steps:.0%})" if steps else ""
            fallbacks = f"{row.get('fallbacks') or 0} / {steps} steps{share}"
        else:
            fallbacks = "n/a"
        cells = " | ".join(_score_text(row["scores"].get(s)) for s in scenarios)
        lines.append(
            f"| {rank} | {row['label']} | {'LLM' if row['kind'] == 'llm' else 'baseline'} | "
            f"{cells} | {'-' if mean is None else f'{mean:.3f}'} | {fallbacks} | "
            f"{row['scoring_version']} | {row.get('date', '')} |"
        )
    lines += [
        "",
        "**Fallbacks** are the steps the heuristic policy played because the model's "
        "request failed or its reply was not a valid action; a row with fallbacks is "
        "partly the heuristic's score.",
        "",
    ]
    if expert:
        lines += _render_expert(expert)
    lines += [
        "## Settings",
        "",
    ]
    for row in ordered:
        errors = f"; {row['errors']} failed episode(s) scored 0" if row.get("errors") else ""
        lines.append(
            f"- **{row['label']}**: {row.get('settings') or 'settings not recorded'}{errors}."
        )
    if not any(row["kind"] == "llm" for row in rows):
        lines += [
            "",
            "## LLM agents",
            "",
            "No LLM has been benchmarked under the current `SCORING_VERSION` yet: that "
            "needs an endpoint and an API key. To add rows, copy "
            "`scripts/benchmark.example.yaml`, list the models, set their keys and run "
            "`python scripts/benchmark.py --config <file>`. LLM numbers measured before "
            "scores were versioned (Qwen 2.5-72B in the README) are historical and not "
            "comparable.",
        ]
    lines += [
        "",
        "## Reproducing",
        "",
        "```bash",
        "python scripts/benchmark.py --baselines-only              # the baseline rows",
        "python scripts/benchmark.py --config benchmark.yaml       # add or update LLM rows",
        "```",
        "",
        "The scenarios are fixed (each has its own seed), so the deterministic policies "
        "always give the same scores; the random policy is averaged over seeds.",
        "",
    ]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, help="YAML file listing the models to benchmark")
    parser.add_argument(
        "--baselines-only", action="store_true", help="Run only the built-in policies"
    )
    parser.add_argument(
        "--baselines",
        nargs="*",
        default=list(BASELINE_POLICIES),
        choices=BASELINE_POLICIES,
        help="Built-in policies to include (default: all; none with an empty list)",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=list(SHIPPED_SCENARIOS),
        help="(default: every hand-authored scenario)",
    )
    parser.add_argument(
        "--seeds", type=int, default=10, help="Seeds for the random policy (default: 10)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="No endpoints: every reply is the no-op action (checks the pipeline only)",
    )
    parser.add_argument(
        "--skip-missing-keys",
        action="store_true",
        help="Skip models whose API key variable is unset instead of stopping",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--leaderboard",
        type=Path,
        help="Markdown file to generate (default: docs/LEADERBOARD.md; with --dry-run, "
        "LEADERBOARD.md in --output-dir)",
    )
    parser.add_argument("--verbose", action="store_true", help="Print every episode's log lines")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.seeds < 1:
        parser.error("--seeds must be at least 1")
    if not args.config and not args.baselines_only:
        parser.error("pass --config FILE, or --baselines-only")

    models: List[Dict[str, Any]] = []
    if args.config and not args.baselines_only:
        try:
            models = load_config(args.config)
        except (OSError, ConfigError, yaml.YAMLError) as exc:
            parser.error(str(exc))
    if not args.dry_run:
        missing = [m for m in models if m["api_key_env"] and not os.getenv(m["api_key_env"])]
        for m in missing:
            print(
                f"[WARN] {m['name']}: ${m['api_key_env']} is not set",
                file=sys.stderr,
            )
        if missing and not args.skip_missing_keys:
            parser.error("API key(s) missing; set them or pass --skip-missing-keys")
        models = [m for m in models if m not in missing]

    leaderboard = args.leaderboard
    if leaderboard is None:
        leaderboard = args.output_dir / "LEADERBOARD.md" if args.dry_run else DEFAULT_LEADERBOARD
    meta = base_meta(
        kind="benchmark",
        dry_run=args.dry_run,
        scenarios=args.scenarios,
        seeds=args.seeds,
        models=models,
        baselines=args.baselines,
    )

    episodes: List[LLMEpisode] = []
    for model in models:
        print(f"model {model['name']} ...", file=sys.stderr, flush=True)
        episodes += run_model(model, args.scenarios, args.dry_run, quiet=not args.verbose)
    rows = llm_rows(models, episodes, meta["date"], args.dry_run)
    rows += baseline_rows(args.baselines, args.scenarios, args.seeds, meta["date"])
    expert = expert_block(args.baselines, args.seeds, meta["date"]) if args.baselines else None

    write_results(args.output_dir, episodes, summarize(episodes), {**meta, "rows": rows})

    data_path = leaderboard.with_name("leaderboard.json")
    old_rows: List[Dict[str, Any]] = []
    if data_path.exists():
        old = json.loads(data_path.read_text(encoding="utf-8"))
        old_rows = old.get("rows", [])
        if expert is None and str(old.get("scoring_version")) == str(SCORING_VERSION):
            expert = old.get("expert")  # keep the last expert table
    all_rows = merge_rows(old_rows, rows)
    leaderboard.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "scoring_version": SCORING_VERSION,
        "scenarios": args.scenarios,
        "rows": all_rows,
    }
    if expert is not None:
        payload["expert"] = expert
    data_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    leaderboard.write_text(render_leaderboard(all_rows, args.scenarios, expert), encoding="utf-8")

    for row in sorted(all_rows, key=lambda r: -(row_mean(r, args.scenarios) or -1.0)):
        mean = row_mean(row, args.scenarios)
        print(f"{row['label']:<40} {'-' if mean is None else f'{mean:.4f}'}")
    print(f"Wrote {leaderboard} and {data_path}; results in {args.output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
