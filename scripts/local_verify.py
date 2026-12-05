"""
Local verification for the Adaptive Project Manager Environment.

Checks that the scenario registry is complete and that episode logs follow the
structured [START] / [STEP] / [END] format.

Usage (from the repository root):
    python scripts/local_verify.py              # generate a log with the heuristic policy
    python scripts/local_verify.py --log FILE   # check a saved inference.py log instead
"""

import argparse
import contextlib
import io
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def test_output_parsing(content: str, source: str) -> bool:
    print(f"--- Testing Output Parsing ({source}) ---")

    start_pattern = r"\[START\] task=([\w\-]+)"
    step_pattern = r"\[STEP\] day=(\d+) action=(\{.*?\}) reward=([\-\d\.]+)"
    end_pattern = r"\[END\] task=([\w\-]+) score=([\d\.]+)"
    # Written by inference.py before each [END]; optional (the in-process
    # heuristic log has none, since no LLM is involved).
    stats_pattern = r"\[STATS\] task=([\w\-]+) .*?fallbacks=(\d+)"

    starts = re.findall(start_pattern, content)
    steps = re.findall(step_pattern, content)
    ends = re.findall(end_pattern, content)
    stats = re.findall(stats_pattern, content)

    print(f"Found {len(starts)} [START] tags: {starts}")
    print(f"Found {len(steps)} [STEP] tags")
    print(f"Found {len(ends)} [END] tags: {ends}")
    if stats:
        print(f"Found {len(stats)} [STATS] tags: {stats}")
        fallbacks = sum(int(n) for _task, n in stats)
        if fallbacks:
            print(
                f"[WARN] {fallbacks} step(s) were played by the heuristic fallback, "
                "not the LLM; the scores are not pure LLM scores"
            )

    ok = True
    if not starts:
        print("[FAIL] No [START] tags found")
        ok = False
    if not steps:
        print("[FAIL] No [STEP] tags found")
        ok = False
    if not ends:
        print("[FAIL] No [END] tags found")
        ok = False

    for day, action_json, _reward in steps:
        try:
            json.loads(action_json)
        except json.JSONDecodeError as e:
            print(f"[FAIL] Invalid JSON in step day {day}: {e}")
            ok = False

    for _task, score in ends:
        if not 0.0 <= float(score) <= 1.0:
            print(f"[FAIL] Score out of range: {score}")
            ok = False

    if len(starts) != len(ends):
        print("[FAIL] Mismatch between START and END tags")
        ok = False

    if ok:
        print("[PASS] Output parsing structure looks correct")
    return ok


def test_task_validation() -> bool:
    print("--- Testing Task Validation ---")
    try:
        from apm_env.tasks import TASK_REGISTRY
    except Exception as e:
        print(f"[FAIL] Could not import TASK_REGISTRY: {e}")
        return False

    required = ["easy", "medium", "hard"]
    found = list(TASK_REGISTRY.keys())
    missing = [r for r in required if r not in found]
    if missing:
        print(f"[FAIL] Missing required tasks in registry: {missing}")
        return False
    print(f"[PASS] TASK_REGISTRY contains: {found}")
    return True


def generate_heuristic_log() -> str:
    """Run every scenario in-process with the heuristic policy and capture the log."""
    from apm_env.server.environment import AdaptiveProjectManagerEnv
    from inference import TASKS, get_heuristic_action, log_end, log_start, log_step

    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        for task_id in TASKS:
            env = AdaptiveProjectManagerEnv()
            obs = env.reset(task_id=task_id)
            log_start(task=task_id)
            while not obs.done:
                action = get_heuristic_action(
                    tasks=obs.tasks,
                    employees=obs.employees,
                    day=obs.day,
                    days_remaining=obs.days_remaining,
                    average_burnout=obs.average_burnout,
                )
                obs = env.step(action)
                log_step(
                    day=obs.day,
                    action={
                        "assignments": [
                            {"e": a.employee_id, "t": a.task_id} for a in action.assignments
                        ],
                        "contingency": action.contingency_action,
                    },
                    reward=obs.reward or 0.0,
                )
            log_end(task=task_id, score=obs.final_score or 0.0)
    return buffer.getvalue()


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--log", type=Path, help="Saved output of inference.py to check")
    args = parser.parse_args()

    tasks_ok = test_task_validation()

    if args.log:
        content, source = args.log.read_text(encoding="utf-8"), str(args.log)
    else:
        content, source = generate_heuristic_log(), "heuristic policy, generated in-process"
    parsing_ok = test_output_parsing(content, source)

    if tasks_ok and parsing_ok:
        print("\n[SUCCESS] Local verification PASSED.")
        return 0
    print("\n[FAILURE] Local verification failed some checks.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
