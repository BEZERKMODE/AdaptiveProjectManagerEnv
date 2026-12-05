"""
Evaluate policies across scenarios and seeds.

Runs every policy on every scenario in-process, writes the per-episode
results and the aggregates (mean, standard deviation, min and max of the
final score and the episode length) as JSON and CSV, and prints a summary
table.

Seeds: the scenarios are fixed (each uses its own seed; the environment
ignores reset(seed=...)), so a seed only changes what a stochastic policy
does. A deterministic policy (heuristic, idle) gives the same episode for
every seed and is run once per scenario; a stochastic one (random) is run
once per seed, 0 to --seeds - 1.

Usage (from the repository root):
    python scripts/evaluate.py                                  # all policies, all scenarios, 10 seeds
    python scripts/evaluate.py --policies heuristic random --scenarios easy --seeds 3
    python scripts/evaluate.py --output-dir outputs/eval-v2     # where results.json/.csv go
    python scripts/evaluate.py --trajectories outputs/traj      # also log every episode as JSONL

Outputs (in --output-dir, default outputs/evaluation/):
    results.json  {"meta": {...}, "summary": [...], "episodes": [...]}
    results.csv   one row per (policy, scenario): the summary
"""

import argparse
import csv
import json
import statistics
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from apm_env.graders import SCORING_VERSION  # noqa: E402
from apm_env.policies import POLICY_REGISTRY, EpisodeOutcome, make_policy, run_episode  # noqa: E402
from apm_env.server.info import package_version  # noqa: E402
from apm_env.trajectories import TrajectoryWriter, trajectory_filename  # noqa: E402

DEFAULT_SCENARIOS = ("easy", "medium", "hard")
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "evaluation"

SUMMARY_FIELDS = (
    "policy",
    "scenario",
    "episodes",
    "seeds",
    "score_mean",
    "score_std",
    "score_min",
    "score_max",
    "length_mean",
    "length_std",
    "length_min",
    "length_max",
    "return_mean",
)


def _stats(values: Sequence[float]) -> Dict[str, float]:
    return {
        "mean": statistics.fmean(values),
        # Sample standard deviation; 0 for a single episode.
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def evaluate(
    policies: Sequence[str],
    scenarios: Sequence[str],
    seeds: int,
    trajectories: Optional[Path] = None,
) -> List[EpisodeOutcome]:
    """
    Every episode: each policy on each scenario, once per seed if stochastic.

    With ``trajectories``, each episode is also written there as JSONL
    (<policy>_<scenario>[_<seed>].jsonl; see apm_env.trajectories).
    """
    episodes = []
    for name in policies:
        policy = make_policy(name)
        policy_seeds: List[Optional[int]] = [None] if policy.deterministic else list(range(seeds))
        for task_id in scenarios:
            for seed in policy_seeds:
                if trajectories is None:
                    episodes.append(run_episode(policy, task_id, seed))
                    continue
                path = trajectories / trajectory_filename(name, task_id, seed)
                with TrajectoryWriter(path) as writer:
                    episodes.append(run_episode(policy, task_id, seed, trajectory=writer))
    return episodes


def summarize(episodes: Sequence[EpisodeOutcome]) -> List[Dict[str, Any]]:
    """One row per (policy, scenario), in the order first seen."""
    groups: Dict[tuple, List[EpisodeOutcome]] = {}
    for ep in episodes:
        groups.setdefault((ep.policy, ep.task_id), []).append(ep)
    rows = []
    for (policy, task_id), group in groups.items():
        score = _stats([ep.final_score for ep in group])
        length = _stats([float(ep.steps) for ep in group])
        seeds = [ep.seed for ep in group if ep.seed is not None]
        rows.append(
            {
                "policy": policy,
                "scenario": task_id,
                "episodes": len(group),
                # "deterministic" when the policy ignores the seed
                "seeds": f"{min(seeds)}-{max(seeds)}" if seeds else "deterministic",
                **{f"score_{k}": v for k, v in score.items()},
                **{f"length_{k}": v for k, v in length.items()},
                "return_mean": statistics.fmean(ep.episode_return for ep in group),
            }
        )
    return rows


def write_results(
    output_dir: Path,
    episodes: Sequence[EpisodeOutcome],
    summary: Sequence[Dict[str, Any]],
    meta: Dict[str, Any],
) -> None:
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


def format_table(summary: Sequence[Dict[str, Any]]) -> str:
    header = (
        f"{'policy':<12} {'scenario':<9} {'n':>3}  {'score mean':>10} {'std':>6} "
        f"{'min':>6} {'max':>6}  {'length mean':>11} {'std':>5} {'min':>4} {'max':>4}"
    )
    lines = [header, "-" * len(header)]
    for row in summary:
        lines.append(
            f"{row['policy']:<12} {row['scenario']:<9} {row['episodes']:>3}  "
            f"{row['score_mean']:>10.4f} {row['score_std']:>6.4f} "
            f"{row['score_min']:>6.4f} {row['score_max']:>6.4f}  "
            f"{row['length_mean']:>11.1f} {row['length_std']:>5.1f} "
            f"{row['length_min']:>4.0f} {row['length_max']:>4.0f}"
        )
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--policies",
        nargs="+",
        default=list(POLICY_REGISTRY),
        choices=sorted(POLICY_REGISTRY),
        help="Policies to evaluate (default: all)",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=list(DEFAULT_SCENARIOS),
        help="Scenario ids (default: easy medium hard)",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=10,
        help="Seeds 0..N-1 for stochastic policies (default: 10)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Where to write results.json and results.csv (default: outputs/evaluation)",
    )
    parser.add_argument(
        "--trajectories",
        type=Path,
        metavar="DIR",
        help="Also write every episode to DIR as JSONL (docs/TRAJECTORIES.md)",
    )
    args = parser.parse_args(argv)
    if args.seeds < 1:
        parser.error("--seeds must be at least 1")

    episodes = evaluate(args.policies, args.scenarios, args.seeds, args.trajectories)
    summary = summarize(episodes)
    meta = {
        "policies": args.policies,
        "scenarios": args.scenarios,
        "seeds": args.seeds,
        "scoring_version": SCORING_VERSION,
        "package_version": package_version(),
        "note": (
            "Scenarios are fixed; seeds only drive stochastic policies. "
            "Deterministic policies are run once per scenario."
        ),
    }
    write_results(args.output_dir, episodes, summary, meta)

    print(format_table(summary))
    print(
        f"\nscoring_version={SCORING_VERSION} package_version={meta['package_version']}; "
        f"deterministic policies run once per scenario, stochastic ones over seeds "
        f"0-{args.seeds - 1}."
    )
    print(f"Wrote {args.output_dir / 'results.json'} and {args.output_dir / 'results.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
