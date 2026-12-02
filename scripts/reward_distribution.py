"""
Measure the distribution of raw (unscaled) step rewards across rollouts.

Runs the heuristic policy from inference.py, a seeded random policy and an
idle policy (never assigns anyone, which maximizes overdue penalties) over
every scenario, collects each step's raw reward (observation.raw_reward) and
prints its percentiles, plus how each candidate scaling would treat it: the
share of steps a hard clip would saturate, and the scaled value of the
largest rewards. Used to choose the reward scaling (plan #42).

Usage (from the repository root):
    python scripts/reward_distribution.py               # 200 random episodes per scenario
    python scripts/reward_distribution.py --episodes 50
"""

import argparse
import math
import random
import sys
from pathlib import Path
from typing import Callable, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from apm_env.models import Assignment, ProjectAction, ProjectObservation  # noqa: E402
from apm_env.server.environment import AdaptiveProjectManagerEnv  # noqa: E402
from inference import get_heuristic_action  # noqa: E402

SCENARIOS = ("easy", "medium", "hard")
CONTINGENCIES = (
    "none",
    "request_overtime",
    "hire_contractor",
    "defer_low_priority_work",
    "request_emergency_funding",
)


def heuristic_policy(obs: ProjectObservation) -> ProjectAction:
    return get_heuristic_action(
        tasks=obs.tasks,
        employees=obs.employees,
        day=obs.day,
        days_remaining=obs.days_remaining,
        average_burnout=obs.average_burnout,
    )


def idle_policy(obs: ProjectObservation) -> ProjectAction:
    return ProjectAction()


def make_random_policy(rng: random.Random) -> Callable[[ProjectObservation], ProjectAction]:
    """
    Random policy over valid-shaped actions.

    Each available employee is assigned to a random workable task with
    probability 0.7 (otherwise left alone); the contingency is "none" 80% of
    the time; occasionally a random task is escalated.
    """

    def policy(obs: ProjectObservation) -> ProjectAction:
        done = {t.id for t in obs.tasks if t.status == "done"}
        workable = [
            t.id
            for t in obs.tasks
            if t.status in ("todo", "in_progress") and all(d in done for d in t.dependencies)
        ]
        assignments = []
        for emp in obs.employees:
            if emp.available and workable and rng.random() < 0.7:
                assignments.append(Assignment(employee_id=emp.id, task_id=rng.choice(workable)))
        contingency = "none" if rng.random() < 0.8 else rng.choice(CONTINGENCIES[1:])
        reprioritized = [rng.choice(obs.tasks).id] if rng.random() < 0.1 else []
        return ProjectAction(
            assignments=assignments,
            reprioritized_tasks=reprioritized,
            contingency_action=contingency,
        )

    return policy


def rollout(task_id: str, policy: Callable[[ProjectObservation], ProjectAction]) -> List[float]:
    env = AdaptiveProjectManagerEnv()
    obs = env.reset(task_id=task_id)
    raws = []
    while not obs.done:
        obs = env.step(policy(obs))
        raws.append(obs.raw_reward)
    return raws


def percentile(sorted_values: List[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    idx = min(len(sorted_values) - 1, max(0, round(q * (len(sorted_values) - 1))))
    return sorted_values[idx]


def summarize(label: str, raws: List[float]) -> None:
    values = sorted(raws)
    n = len(values)
    qs = (0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0)
    print(f"\n== {label}: {n} steps ==")
    print(
        "  percentiles: " + ", ".join(f"p{int(q * 100)}={percentile(values, q):+.2f}" for q in qs)
    )
    for divisor in (10.0, 20.0, 30.0, 40.0):
        clipped = sum(1 for v in values if abs(v) > divisor)
        print(f"  clip(raw/{divisor:g}, -1, 1): {clipped} steps saturated ({clipped / n:.1%})")
    for scale in (10.0, 15.0, 20.0):
        top = values[-1]
        print(
            f"  tanh(raw/{scale:g}): max raw {top:+.2f} -> {math.tanh(top / scale):+.3f}, "
            f"p99 {percentile(values, 0.99):+.2f} -> {math.tanh(percentile(values, 0.99) / scale):+.3f}, "
            f"min {values[0]:+.2f} -> {math.tanh(values[0] / scale):+.3f}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--episodes", type=int, default=200, help="Random-policy episodes per scenario"
    )
    args = parser.parse_args()

    per_policy: Dict[str, List[float]] = {"heuristic": [], "idle": [], "random": []}
    for task_id in SCENARIOS:
        heuristic = rollout(task_id, heuristic_policy)
        per_policy["heuristic"].extend(heuristic)
        summarize(f"{task_id} / heuristic", heuristic)

        idle = rollout(task_id, idle_policy)
        per_policy["idle"].extend(idle)
        summarize(f"{task_id} / idle", idle)

        random_raws: List[float] = []
        for seed in range(args.episodes):
            random_raws.extend(rollout(task_id, make_random_policy(random.Random(seed))))
        per_policy["random"].extend(random_raws)
        summarize(f"{task_id} / random x{args.episodes}", random_raws)

    summarize("all / heuristic", per_policy["heuristic"])
    summarize("all / idle", per_policy["idle"])
    summarize("all / random", per_policy["random"])
    summarize("all", [r for raws in per_policy.values() for r in raws])
    return 0


if __name__ == "__main__":
    sys.exit(main())
