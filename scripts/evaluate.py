"""
Evaluate policies across scenarios and seeds.

Runs every policy on every scenario in-process, writes the per-episode
results and the aggregates (mean, standard deviation, min and max of the
final score and the episode length) as JSON and CSV, and prints a summary
table.

Seeds: the fixed scenarios each use their own seed (the environment
ignores reset(seed=...) for them), so a seed only changes what a stochastic
policy does. A deterministic policy (heuristic, idle) gives the same episode
for every seed and is run once per scenario; a stochastic one (random) is run
once per seed, 0 to --seeds - 1. A generated scenario (generated_easy, ...)
is played as scenario 0 unless --split is given.

Generalisation (--split train|test --n N): every policy plays N generated
projects of each scenario, the first N seeds of the split
(apm_env/tasks/splits.py; the train and test seeds are disjoint). A
stochastic policy is seeded with each project's seed, so it too plays one
episode per project. Only generated scenarios take a split; without
--scenarios it uses generated_easy, generated_medium and generated_hard.

Curriculum (--curriculum): every policy plays the scenarios of the
curriculum (apm_env/tasks/curriculum.py), easy to expert; the generated ones
on the first --n seeds of --split (default: test), the fixed ones as usual.
Besides the per-scenario table it prints each stage's mean score (the mean
of its scenarios' means), which is also stored in results.json under
meta.curriculum.

Usage (from the repository root):
    python scripts/evaluate.py                                  # all policies, all hand-authored scenarios, 10 seeds
    python scripts/evaluate.py --policies heuristic random --scenarios easy --seeds 3
    python scripts/evaluate.py --output-dir outputs/eval-v2     # where results.json/.csv go
    python scripts/evaluate.py --trajectories outputs/traj      # also log every episode as JSONL
    python scripts/evaluate.py --split test --n 100             # 100 held-out generated projects per scenario
    python scripts/evaluate.py --curriculum --policies heuristic   # stage by stage, easy to expert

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
from apm_env.tasks import SHIPPED_SCENARIOS, TASK_REGISTRY, is_seeded  # noqa: E402
from apm_env.tasks.curriculum import CURRICULUM, curriculum_task_ids  # noqa: E402
from apm_env.tasks.splits import SPLITS, split_seeds  # noqa: E402
from apm_env.trajectories import TrajectoryWriter, trajectory_filename  # noqa: E402

# Every hand-authored scenario
DEFAULT_SCENARIOS = SHIPPED_SCENARIOS
GENERATED_SCENARIOS = ("generated_easy", "generated_medium", "generated_hard", "generated_expert")
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "evaluation"

SUMMARY_FIELDS = (
    "policy",
    "scenario",
    "episodes",
    "seeds",
    "scenario_seeds",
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
    scenario_seeds: Optional[Sequence[int]] = None,
) -> List[EpisodeOutcome]:
    """
    Every episode: each policy on each scenario, once per seed if stochastic.

    With ``scenario_seeds`` (generated scenarios only), each policy instead
    plays each scenario once per scenario seed, a stochastic policy seeded
    with it. With ``trajectories``, each episode is also written there as
    JSONL (<policy>_<scenario>[_<seed>].jsonl; see apm_env.trajectories).
    """
    episodes = []
    for name in policies:
        policy = make_policy(name)
        runs: List[tuple] = []
        if scenario_seeds is not None:
            for s in scenario_seeds:
                runs.append((None if policy.deterministic else s, s))
        elif policy.deterministic:
            runs.append((None, None))
        else:
            runs.extend((seed, None) for seed in range(seeds))
        for task_id in scenarios:
            for seed, scenario_seed in runs:
                if trajectories is None:
                    episodes.append(run_episode(policy, task_id, seed, scenario_seed=scenario_seed))
                    continue
                parts = (name, task_id, seed if scenario_seed is None else scenario_seed)
                path = trajectories / trajectory_filename(*parts)
                with TrajectoryWriter(path) as writer:
                    episodes.append(
                        run_episode(
                            policy, task_id, seed, trajectory=writer, scenario_seed=scenario_seed
                        )
                    )
    return episodes


def _seed_range(seeds: Sequence[int]) -> str:
    return f"{min(seeds)}-{max(seeds)}" if seeds else ""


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
        scenario_seeds = [ep.scenario_seed for ep in group if ep.scenario_seed is not None]
        rows.append(
            {
                "policy": policy,
                "scenario": task_id,
                "episodes": len(group),
                # "deterministic" when the policy ignores the seed
                "seeds": _seed_range(seeds) or "deterministic",
                # Generated projects played (empty for fixed scenarios)
                "scenario_seeds": _seed_range(scenario_seeds),
                **{f"score_{k}": v for k, v in score.items()},
                **{f"length_{k}": v for k, v in length.items()},
                "return_mean": statistics.fmean(ep.episode_return for ep in group),
            }
        )
    return rows


def stage_summary(summary: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Each policy's mean score per curriculum stage: the mean of its scenarios' means.

    One row per (policy, stage), stages in curriculum order; a stage none of
    whose scenarios was played is left out.
    """
    means = {(row["policy"], row["scenario"]): row["score_mean"] for row in summary}
    policies = list(dict.fromkeys(row["policy"] for row in summary))
    rows = []
    for policy in policies:
        for stage in CURRICULUM:
            played = [means[(policy, t)] for t in stage.task_ids if (policy, t) in means]
            if played:
                rows.append(
                    {
                        "policy": policy,
                        "stage": stage.name,
                        "scenarios": len(played),
                        "score_mean": statistics.fmean(played),
                    }
                )
    return rows


def format_stages(stages: Sequence[Dict[str, Any]]) -> str:
    lines = [f"{'policy':<12} {'stage':<8} {'scenarios':>9}  {'score mean':>10}"]
    lines.append("-" * len(lines[0]))
    for row in stages:
        lines.append(
            f"{row['policy']:<12} {row['stage']:<8} {row['scenarios']:>9}  {row['score_mean']:>10.4f}"
        )
    return "\n".join(lines)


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
    width = max([9, *(len(row["scenario"]) for row in summary)])
    header = (
        f"{'policy':<12} {'scenario':<{width}} {'n':>3}  {'score mean':>10} {'std':>6} "
        f"{'min':>6} {'max':>6}  {'length mean':>11} {'std':>5} {'min':>4} {'max':>4}"
    )
    lines = [header, "-" * len(header)]
    for row in summary:
        lines.append(
            f"{row['policy']:<12} {row['scenario']:<{width}} {row['episodes']:>3}  "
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
        default=None,
        help="Scenario ids (default: every hand-authored scenario; with --split, the generated ones)",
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
    parser.add_argument(
        "--split",
        choices=sorted(SPLITS),
        help="Play generated projects from this seed split (apm_env/tasks/splits.py)",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=20,
        help="With --split: generated projects per scenario, its first N seeds (default: 20)",
    )
    parser.add_argument(
        "--curriculum",
        action="store_true",
        help="Play the curriculum's scenarios (apm_env/tasks/curriculum.py) and report each "
        "stage's mean; generated ones on --split (default: test)",
    )
    args = parser.parse_args(argv)
    if args.seeds < 1:
        parser.error("--seeds must be at least 1")
    if args.curriculum:
        return _main_curriculum(parser, args)
    scenarios = args.scenarios
    scenario_seeds: Optional[List[int]] = None
    if args.split is not None:
        if args.n < 1:
            parser.error("--n must be at least 1")
        if scenarios is None:
            scenarios = list(GENERATED_SCENARIOS)
        fixed = [s for s in scenarios if s not in TASK_REGISTRY or not is_seeded(TASK_REGISTRY[s])]
        if fixed:
            parser.error(f"--split needs generated scenarios; not generated: {', '.join(fixed)}")
        scenario_seeds = split_seeds(args.split, args.n)
    elif scenarios is None:
        scenarios = list(DEFAULT_SCENARIOS)

    episodes = evaluate(
        args.policies, scenarios, args.seeds, args.trajectories, scenario_seeds=scenario_seeds
    )
    summary = summarize(episodes)
    meta = {
        "policies": args.policies,
        "scenarios": scenarios,
        "seeds": args.seeds,
        "split": args.split,
        "scenario_seeds": scenario_seeds,
        "scoring_version": SCORING_VERSION,
        "package_version": package_version(),
        "note": (
            "Fixed scenarios ignore the seed; seeds only drive stochastic policies, and "
            "deterministic policies are run once per scenario."
            if args.split is None
            else f"Generated projects from the {args.split} split (seeds "
            f"{_seed_range(scenario_seeds or [])}), one episode per policy and project; "
            "stochastic policies are seeded with the project's seed."
        ),
    }
    write_results(args.output_dir, episodes, summary, meta)

    print(format_table(summary))
    detail = (
        meta["note"]
        if args.split
        else "deterministic policies run once per scenario, stochastic ones over seeds "
        f"0-{args.seeds - 1}."
    )
    print(
        f"\nscoring_version={SCORING_VERSION} package_version={meta['package_version']}; " + detail
    )
    print(f"Wrote {args.output_dir / 'results.json'} and {args.output_dir / 'results.csv'}")
    return 0


def _main_curriculum(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    """--curriculum: fixed scenarios as usual, generated ones on the split's first N seeds."""
    if args.scenarios is not None:
        parser.error("--curriculum plays the curriculum's scenarios; drop --scenarios")
    if args.n < 1:
        parser.error("--n must be at least 1")
    split = args.split or "test"
    scenario_seeds = split_seeds(split, args.n)
    scenarios = curriculum_task_ids()
    fixed = [s for s in scenarios if not is_seeded(TASK_REGISTRY[s])]
    generated = [s for s in scenarios if is_seeded(TASK_REGISTRY[s])]
    episodes = evaluate(args.policies, fixed, args.seeds, args.trajectories)
    episodes += evaluate(
        args.policies, generated, args.seeds, args.trajectories, scenario_seeds=scenario_seeds
    )
    # Back in curriculum order (stable within a scenario)
    order = {task_id: i for i, task_id in enumerate(scenarios)}
    policy_order = {name: i for i, name in enumerate(args.policies)}
    episodes.sort(key=lambda ep: (policy_order[ep.policy], order[ep.task_id]))
    summary = summarize(episodes)
    stages = stage_summary(summary)
    meta = {
        "policies": args.policies,
        "scenarios": scenarios,
        "seeds": args.seeds,
        "split": split,
        "scenario_seeds": scenario_seeds,
        "scoring_version": SCORING_VERSION,
        "package_version": package_version(),
        "curriculum": {
            "stages": [{"name": st.name, "task_ids": list(st.task_ids)} for st in CURRICULUM],
            "summary": stages,
        },
        "note": (
            f"Curriculum: fixed scenarios as usual; generated ones on the {split} split "
            f"(seeds {_seed_range(scenario_seeds)}), one episode per policy and project. A "
            "stage's score is the mean of its scenarios' mean scores."
        ),
    }
    write_results(args.output_dir, episodes, summary, meta)
    print(format_table(summary))
    print()
    print(format_stages(stages))
    print(
        f"\nscoring_version={SCORING_VERSION} package_version={meta['package_version']}; "
        + meta["note"]
    )
    print(f"Wrote {args.output_dir / 'results.json'} and {args.output_dir / 'results.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
