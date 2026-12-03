"""
Measure simulation speed in steps per second (plan #118).

Plays whole episodes on every scenario and reports steps/second for

- ``env``: the raw AdaptiveProjectManagerEnv driven by the heuristic and the
  random policy (policy time included);
- ``gym``: the Gymnasium wrapper (needs the ``rl`` extra) driven by a
  uniformly random action among those the masks allow (observation encoding
  and mask computation included).

Timings depend on the machine, so this is a tool to compare before and after
a change on the same machine, not a CI check.

Usage (from the repository root):
    python scripts/benchmark_speed.py
    python scripts/benchmark_speed.py --scenarios easy hard --episodes 5
    python scripts/benchmark_speed.py --profile easy       # cProfile of --episodes raw-env episodes
"""

import argparse
import cProfile
import pstats
import sys
import time
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from apm_env.policies import HeuristicPolicy, Policy, RandomPolicy, run_episode  # noqa: E402
from apm_env.tasks import SHIPPED_SCENARIOS  # noqa: E402

DEFAULT_SCENARIOS = SHIPPED_SCENARIOS + ("generated_hard",)


def time_raw(policy: Policy, task_id: str, episodes: int) -> Tuple[int, float]:
    """(steps, seconds) of ``episodes`` episodes of the raw env."""
    steps = 0
    start = time.perf_counter()
    for k in range(episodes):
        steps += run_episode(policy, task_id, seed=k).steps
    return steps, time.perf_counter() - start


def time_gym(task_id: str, episodes: int) -> Tuple[int, float]:
    """(steps, seconds) of ``episodes`` episodes of the gym wrapper under masked-random play."""
    import numpy as np

    from apm_env.gym_env import ProjectManagerGymEnv

    env = ProjectManagerGymEnv(task_id)
    rng = np.random.default_rng(0)
    nvec = env.action_space.nvec
    steps = 0
    start = time.perf_counter()
    for k in range(episodes):
        env.reset(seed=k)
        done = False
        while not done:
            masks = env.action_masks()
            action, offset = [], 0
            for n in nvec:
                action.append(int(rng.choice(np.flatnonzero(masks[offset : offset + n]))))
                offset += int(n)
            _, _, done, truncated, _ = env.step(np.array(action, dtype=np.int64))
            done = done or truncated
            steps += 1
    return steps, time.perf_counter() - start


def profile_episode(task_id: str, top: int, episodes: int) -> None:
    profiler = cProfile.Profile()
    profiler.enable()
    for k in range(episodes):
        run_episode(HeuristicPolicy(), task_id, seed=k)
    profiler.disable()
    pstats.Stats(profiler).sort_stats("cumulative").print_stats(top)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scenarios", nargs="+", default=list(DEFAULT_SCENARIOS))
    parser.add_argument("--episodes", type=int, default=5, help="Episodes per measurement")
    parser.add_argument(
        "--profile", metavar="SCENARIO", help="Print a cProfile of --episodes episodes"
    )
    parser.add_argument("--top", type=int, default=25, help="Rows of the profile to print")
    args = parser.parse_args(argv)

    if args.profile:
        profile_episode(args.profile, args.top, args.episodes)
        return

    try:
        import apm_env.gym_env  # noqa: F401

        have_gym = True
    except ImportError:
        have_gym = False
        print("(gymnasium not installed: skipping the wrapper; uv sync --extra rl)")

    runs: List[Tuple[str, Callable[[str], Tuple[int, float]]]] = [
        ("env/heuristic", lambda t: time_raw(HeuristicPolicy(), t, args.episodes)),
        ("env/random", lambda t: time_raw(RandomPolicy(0), t, args.episodes)),
    ]
    if have_gym:
        runs.append(("gym/masked-random", lambda t: time_gym(t, args.episodes)))

    print(f"{'scenario':<28}" + "".join(f"{name:>20}" for name, _ in runs) + "   (steps/s)")
    for task_id in args.scenarios:
        cells = []
        for _, run in runs:
            steps, seconds = run(task_id)
            cells.append(f"{steps / seconds:>20,.0f}")
        print(f"{task_id:<28}" + "".join(cells))


if __name__ == "__main__":
    main()
