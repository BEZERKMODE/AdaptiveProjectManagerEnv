"""
Train and test seeds for the generated scenarios (plan #107).

A generated scenario (tasks/generator.py) is picked by reset()'s seed. To
measure whether an agent generalises to projects it has never seen, train
(and tune) only on TRAIN_SEEDS and report results on TEST_SEEDS. The two
ranges are disjoint, so no test project can appear during training:

    from apm_env.tasks.splits import split_seeds
    for seed in split_seeds("train", 1000):     # training projects
        obs = env.reset(task_id="generated_medium", seed=seed)
    ...
    # held-out evaluation: scripts/evaluate.py --split test --n 100

A seed outside both ranges (e.g. negative) belongs to neither split.
"""

from typing import Dict, List, Optional

#: Seeds for training and tuning.
TRAIN_SEEDS = range(0, 1_000_000)
#: Held-out seeds: evaluate on these only, never train or tune on them.
TEST_SEEDS = range(1_000_000, 2_000_000)

SPLITS: Dict[str, range] = {"train": TRAIN_SEEDS, "test": TEST_SEEDS}


def split_seeds(split: str, n: int, offset: int = 0) -> List[int]:
    """
    ``n`` consecutive seeds of ``split``, starting ``offset`` seeds into it.

    Raises:
        ValueError: for an unknown split, a negative ``n`` or ``offset``, or
            more seeds than the split holds.
    """
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r} (known: {', '.join(SPLITS)})")
    if n < 0 or offset < 0:
        raise ValueError("n and offset must not be negative")
    seeds = SPLITS[split]
    if offset + n > len(seeds):
        raise ValueError(f"The {split} split has only {len(seeds)} seeds")
    return list(seeds[offset : offset + n])


def split_of(seed: int) -> Optional[str]:
    """The split ``seed`` belongs to ("train" or "test"), or None."""
    for name, seeds in SPLITS.items():
        if seed in seeds:
            return name
    return None
