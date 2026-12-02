"""
Check or regenerate the golden trajectories in tests/golden/.

Each golden file holds a fixed action script per scenario and the rewards,
final state and final score the environment produced for it
(see tests/golden_trajectories.py). tests/test_golden.py fails when the
environment no longer reproduces them.

Regenerate only after an intended change to the simulation or scoring, and
announce it: say so in the commit message (with "Scoring change: yes" and a
graders/version.py history line if rewards or scores moved), and review the
diff of tests/golden/ before committing.

Usage (from the repository root):
    python scripts/regen_golden.py                    # check only; exit 1 on any difference
    python scripts/regen_golden.py --write            # rewrite the outcomes, keeping each action script
    python scripts/regen_golden.py --write --record-actions
                                                      # also re-record the scripts from the
                                                      # heuristic policy (e.g. after a scenario change)

Nothing is written without --write.
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from tests.golden_trajectories import (  # noqa: E402
    GOLDEN_DIR,
    SCENARIOS,
    differences,
    dump,
    golden_path,
    load,
    play,
    record_heuristic_actions,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--write", action="store_true", help="Rewrite the golden files (required to change them)"
    )
    parser.add_argument(
        "--record-actions",
        action="store_true",
        help="Re-record each action script from the heuristic policy (needs --write)",
    )
    parser.add_argument(
        "scenarios", nargs="*", default=list(SCENARIOS), help="Scenarios (default: all)"
    )
    args = parser.parse_args()
    if args.record_actions and not args.write:
        parser.error("--record-actions changes the golden files, so it needs --write")

    changed = 0
    for task_id in args.scenarios:
        path = golden_path(task_id)
        if args.record_actions or not path.exists():
            if not args.write:
                print(f"[MISSING] {path.relative_to(REPO_ROOT)}; rerun with --write to create it")
                changed += 1
                continue
            actions = record_heuristic_actions(task_id)
        else:
            actions = load(task_id)["actions"]

        record = play(task_id, actions)
        diffs = differences(load(task_id), record) if path.exists() else ["new file"]
        if not diffs:
            print(f"[SAME] {task_id}")
            continue

        changed += 1
        print(f"[DIFF] {task_id}: {len(diffs)} difference(s)")
        for line in diffs[:20]:
            print(f"    {line}")
        if len(diffs) > 20:
            print(f"    ... and {len(diffs) - 20} more")
        if args.write:
            GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
            path.write_text(dump(record), encoding="utf-8")
            print(f"    wrote {path.relative_to(REPO_ROOT)}")

    if changed and not args.write:
        print("\nGolden trajectories differ. If the change is intended, rerun with --write.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
