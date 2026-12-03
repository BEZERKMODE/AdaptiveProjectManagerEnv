"""
Prompt ablation: how much does each optional prompt section help an LLM agent?

Runs prompt variants x scenarios with any OpenAI-compatible endpoint,
in-process (no Docker), through the same loop as inference.py, and writes the
results like scripts/evaluate.py (results.json and results.csv) plus a table
of each variant's mean score and its difference from the baseline prompt.

A variant is "baseline" (no optional sections), one of the features
(dependency_graph, critical_path, events, reward_breakdown), several joined
with "+" (e.g. critical_path+events), or "all". The default runs the
baseline, each feature on its own, and all of them.

LLM sampling is noisy: compare variants with --temperature 0 and several
--repeats, and look at the fallbacks column (days the heuristic played
because the reply was unusable) before reading anything into a difference.

Usage (from the repository root):
    # Check the pipeline without any endpoint or key (no-op replies; the
    # scores are those of doing nothing):
    python scripts/prompt_ablation.py --dry-run --scenarios easy

    # A real ablation (needs HF_TOKEN / API_KEY / OPENAI_API_KEY):
    python scripts/prompt_ablation.py --model Qwen/Qwen2.5-72B-Instruct \\
        --base-url https://router.huggingface.co/v1 --temperature 0 --repeats 3

Outputs (in --output-dir, default outputs/prompt_ablation/):
    results.json  {"meta": {...}, "summary": [...], "episodes": [...]}
    results.csv   one row per (variant, scenario)
"""

import argparse
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import inference  # noqa: E402
from scripts.llm_eval import (  # noqa: E402
    DEFAULT_SCENARIOS,
    base_meta,
    make_client,
    run_llm_episodes,
    summarize,
    write_results,
)

DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "prompt_ablation"
DEFAULT_VARIANTS = ("baseline", *inference.PROMPT_FEATURES, "all")


def parse_variant(name: str) -> inference.PromptOptions:
    """PromptOptions for a variant name ("baseline", "all", or features joined by "+")."""
    if name == "baseline":
        return inference.PromptOptions()
    return inference.PromptOptions.from_features(name.split("+"))


def variant_table(summary: Sequence[Dict[str, Any]], scenarios: Sequence[str]) -> str:
    """Mean score per variant and scenario, the mean over scenarios and its delta to baseline."""
    by_label: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for row in summary:
        by_label.setdefault(row["label"], {})[row["scenario"]] = row
    header = (
        f"{'variant':<40} "
        + " ".join(f"{s:>8}" for s in scenarios)
        + f" {'mean':>7} {'vs base':>8} {'fallbacks':>9} {'chars':>7}"
    )
    lines = [header, "-" * len(header)]
    baseline_mean: Optional[float] = None
    if "baseline" in by_label:
        baseline_mean = statistics.fmean(
            by_label["baseline"][s]["score_mean"] for s in scenarios if s in by_label["baseline"]
        )
    for label, rows in by_label.items():
        means = [rows[s]["score_mean"] for s in scenarios if s in rows]
        mean = statistics.fmean(means)
        delta = "" if baseline_mean is None else f"{mean - baseline_mean:+.4f}"
        lines.append(
            f"{label:<40} "
            + " ".join(
                f"{rows[s]['score_mean']:>8.4f}" if s in rows else f"{'-':>8}" for s in scenarios
            )
            + f" {mean:>7.4f} {delta:>8} {sum(r['fallbacks'] for r in rows.values()):>9}"
            + f" {statistics.fmean(r['prompt_chars_mean'] for r in rows.values()):>7.0f}"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=list(DEFAULT_VARIANTS),
        help="Prompt variants (default: baseline, each feature alone, all)",
    )
    parser.add_argument(
        "--scenarios", nargs="+", default=list(DEFAULT_SCENARIOS), help="(default: all three)"
    )
    parser.add_argument(
        "--repeats", type=int, default=1, help="Episodes per variant and scenario (default: 1)"
    )
    parser.add_argument("--model", default=inference.MODEL_NAME)
    parser.add_argument("--base-url", default=inference.API_BASE_URL)
    parser.add_argument("--temperature", type=float, default=inference.TEMPERATURE)
    parser.add_argument("--max-tokens", type=int, default=inference.MAX_TOKENS)
    parser.add_argument("--timeout", type=float, default=inference.REQUEST_TIMEOUT)
    parser.add_argument("--retries", type=int, default=inference.MAX_RETRIES)
    parser.add_argument(
        "--response-format", choices=inference.RESPONSE_FORMATS, default=inference.RESPONSE_FORMAT
    )
    parser.add_argument("--max-steps", type=int, default=inference.MAX_STEPS)
    parser.add_argument(
        "--no-fallback",
        action="store_true",
        help="Fail an episode (score 0) instead of letting the heuristic play unusable replies",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="No endpoint: every reply is the no-op action (checks the pipeline only)",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--trajectories", type=Path, metavar="DIR")
    parser.add_argument(
        "--verbose", action="store_true", help="Print every episode's [START]/[STEP]/[END] lines"
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    try:
        variants = {name: parse_variant(name) for name in args.variants}
    except ValueError as exc:
        parser.error(str(exc))
    if not args.dry_run and not inference.API_KEY:
        parser.error("no API key: set HF_TOKEN, API_KEY or OPENAI_API_KEY (or pass --dry-run)")

    client = make_client(args.base_url, inference.API_KEY, args.timeout, args.dry_run)
    config = inference.LLMConfig(
        model="dry-run" if args.dry_run else args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        max_retries=args.retries,
        response_format=args.response_format,
    )
    episodes = []
    for name, options in variants.items():
        print(f"variant {name} ...", file=sys.stderr, flush=True)
        trajectories = args.trajectories / name if args.trajectories else None
        episodes += run_llm_episodes(
            client,
            name,
            args.scenarios,
            repeats=args.repeats,
            config=config,
            prompt_options=options,
            allow_fallback=not args.no_fallback,
            max_steps=args.max_steps,
            trajectory_dir=trajectories,
            quiet=not args.verbose,
        )
    summary = summarize(episodes)
    meta = base_meta(
        kind="prompt_ablation",
        dry_run=args.dry_run,
        model=config.model,
        base_url=None if args.dry_run else args.base_url,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        response_format=config.response_format,
        repeats=args.repeats,
        scenarios=args.scenarios,
        variants={name: options.features for name, options in variants.items()},
        allow_fallback=not args.no_fallback,
    )
    write_results(args.output_dir, episodes, summary, meta)

    print(variant_table(summary, args.scenarios))
    errors = sum(1 for ep in episodes if ep.error is not None)
    print(
        f"\nmodel={meta['model']} scoring_version={meta['scoring_version']} "
        f"repeats={args.repeats} temperature={args.temperature} errors={errors}"
        + (" (DRY RUN: no-op replies, not a model's scores)" if args.dry_run else "")
    )
    print(f"Wrote {args.output_dir / 'results.json'} and {args.output_dir / 'results.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
