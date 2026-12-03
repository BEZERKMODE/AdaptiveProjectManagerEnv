"""
Measure the distribution of raw (unscaled) step rewards across rollouts.

Runs the heuristic policy, a seeded random policy and an idle policy (never
assigns anyone, which maximizes overdue penalties) from apm_env.policies over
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
import sys
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from apm_env.policies import HeuristicPolicy, IdlePolicy, Policy, RandomPolicy  # noqa: E402
from apm_env.server.environment import AdaptiveProjectManagerEnv  # noqa: E402

SCENARIOS = ("easy", "medium", "hard")


def rollout(task_id: str, policy: Policy) -> List[float]:
    env = AdaptiveProjectManagerEnv()
    obs = env.reset(task_id=task_id)
    raws = []
    while not obs.done:
        obs = env.step(policy.act(obs))
        # The dense part only: the final step's terminal_score is scaled
        # separately and never clipped (docs/Reward_Design.md, "Terminal Reward").
        raws.append(obs.raw_reward - obs.reward_breakdown["terminal_score"])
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
        heuristic = rollout(task_id, HeuristicPolicy())
        per_policy["heuristic"].extend(heuristic)
        summarize(f"{task_id} / heuristic", heuristic)

        idle = rollout(task_id, IdlePolicy())
        per_policy["idle"].extend(idle)
        summarize(f"{task_id} / idle", idle)

        random_raws: List[float] = []
        for seed in range(args.episodes):
            random_raws.extend(rollout(task_id, RandomPolicy(seed)))
        per_policy["random"].extend(random_raws)
        summarize(f"{task_id} / random x{args.episodes}", random_raws)

    summarize("all / heuristic", per_policy["heuristic"])
    summarize("all / idle", per_policy["idle"])
    summarize("all / random", per_policy["random"])
    summarize("all", [r for raws in per_policy.values() for r in raws])
    return 0


if __name__ == "__main__":
    sys.exit(main())
