"""
Watch a policy play one scenario as text (plan #119).

Prints the ASCII rendering (apm_env/render.py) of the starting state and of
the state after every ``--every`` days, then the final score.

Usage (from the repository root):
    python scripts/play.py --scenario easy --policy heuristic
    python scripts/play.py --scenario hard --policy random --seed 3 --every 5
    python scripts/play.py --scenario generated_medium --scenario-seed 7 --final-only
"""

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from apm_env.policies import POLICY_REGISTRY, make_policy  # noqa: E402
from apm_env.render import render_text  # noqa: E402
from apm_env.server.environment import AdaptiveProjectManagerEnv  # noqa: E402
from apm_env.tasks import TASK_REGISTRY, is_seeded  # noqa: E402


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scenario", default="easy", choices=sorted(TASK_REGISTRY))
    parser.add_argument("--policy", default="heuristic", choices=sorted(POLICY_REGISTRY))
    parser.add_argument("--seed", type=int, default=0, help="Policy seed")
    parser.add_argument("--scenario-seed", type=int, help="Project seed (generated scenarios)")
    parser.add_argument("--every", type=int, default=1, help="Render every N days")
    parser.add_argument("--final-only", action="store_true", help="Render only the last state")
    args = parser.parse_args(argv)

    env = AdaptiveProjectManagerEnv()
    if args.scenario_seed is not None and is_seeded(TASK_REGISTRY[args.scenario]):
        obs = env.reset(task_id=args.scenario, seed=args.scenario_seed)
    else:
        obs = env.reset(task_id=args.scenario)
    policy = make_policy(args.policy)
    policy.reset(args.seed)
    if not args.final_only:
        print(render_text(obs))
    while not obs.done:
        obs = env.step(policy.act(obs))
        if not args.final_only and obs.day % max(1, args.every) == 0 and not obs.done:
            print(render_text(obs))
    print(render_text(obs))
    print(f"Final score: {obs.final_score:.4f}")


if __name__ == "__main__":
    main()
