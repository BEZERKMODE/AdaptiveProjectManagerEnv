"""
Search each fixed scenario for its best known score and a completing plan.

Runs the beam-search planner (apm_env/solvers/beam.py) against the real
environment on every hand-authored scenario (or --scenarios) and reports,
per scenario: whether it found a sequence of actions that delivers every
in-scope task before the deadline (which proves the scenario completable),
the best final score it found (a lower bound on the optimum, never the
optimum: the search is not exhaustive), the heuristic policy's score for
comparison, the settings and the runtime.

The results, with the action sequences themselves, go to --output (default
docs/best_known_scores.json), so anyone can replay them
(apm_env.solvers.replay) and check the claims; tests/test_solver.py does.
The README's "Solvability and best known scores" table is printed at the end.

Usage (from the repository root):
    python scripts/solve.py                                   # strong settings, all scenarios (minutes)
    python scripts/solve.py --scenarios easy --beam-width 2 --random-candidates 2
    python scripts/solve.py --output outputs/solve.json        # don't touch docs/
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from apm_env.graders import SCORING_VERSION  # noqa: E402
from apm_env.solvers import BeamSettings, SolveResult, solve  # noqa: E402
from apm_env.solvers.beam import OBJECTIVES  # noqa: E402
from apm_env.tasks import SHIPPED_SCENARIOS, TASK_REGISTRY, is_seeded  # noqa: E402

DEFAULT_OUTPUT = REPO_ROOT / "docs" / "best_known_scores.json"
# The settings of the published table: strong, but a few minutes in all
STRONG = BeamSettings(beam_width=16, random_candidates=16)


def _actions(actions: Optional[List[Any]]) -> Optional[List[Dict[str, Any]]]:
    if actions is None:
        return None
    return [a.model_dump(exclude_defaults=True) for a in actions]


def result_entry(result: SolveResult) -> Dict[str, Any]:
    return {
        **result.summary(),
        "best_actions": _actions(result.actions),
        "completing_actions": _actions(result.completing_actions),
    }


def format_table(entries: List[Dict[str, Any]]) -> str:
    lines = [
        "| Scenario | Completable? | Best known score (lower bound) | Heuristic | "
        "Beam (width, random candidates) | Runtime |",
        "|---|---|---:|---:|---|---:|",
    ]
    for e in entries:
        if e["completable"]:
            completable = f"yes (score {e['completing_score']:.3f})"
        else:
            completable = f"not shown ({e['least_undelivered_effort']:.1f} effort left at best)"
        settings = e["settings"]
        lines.append(
            f"| `{e['task_id']}` | {completable} | {e['best_score']:.3f} | "
            f"{e['heuristic_score']:.3f} | {settings['beam_width']}, "
            f"{settings['random_candidates']} | {e['runtime_seconds']:.0f} s |"
        )
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--scenarios", nargs="+", default=list(SHIPPED_SCENARIOS))
    parser.add_argument("--beam-width", type=int, default=STRONG.beam_width)
    parser.add_argument("--random-candidates", type=int, default=STRONG.random_candidates)
    parser.add_argument("--objective", choices=OBJECTIVES, default=STRONG.objective)
    parser.add_argument("--seed", type=int, default=0, help="Seed of the randomised candidates")
    parser.add_argument(
        "--time-limit", type=float, help="Seconds per scenario (the best found so far is kept)"
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    for task_id in args.scenarios:
        if task_id not in TASK_REGISTRY:
            parser.error(f"unknown scenario {task_id!r}")
        if is_seeded(TASK_REGISTRY[task_id]):
            parser.error(f"{task_id} is generated; the planner works on fixed scenarios")
    try:
        settings = BeamSettings(
            beam_width=args.beam_width,
            random_candidates=args.random_candidates,
            seed=args.seed,
            time_limit=args.time_limit,
            objective=args.objective,
        )
    except ValueError as exc:
        parser.error(str(exc))

    entries = []
    for task_id in args.scenarios:
        print(f"{task_id} ...", file=sys.stderr, flush=True)
        result = solve(task_id, settings)
        entries.append(result_entry(result))
        print(
            f"  completable={result.completable} best={result.score:.4f} "
            f"heuristic={result.heuristic_score:.4f} ({result.runtime:.1f} s)",
            file=sys.stderr,
            flush=True,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {"scoring_version": SCORING_VERSION, "scenarios": entries}
    args.output.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(format_table(entries))
    print(f"\nWrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
