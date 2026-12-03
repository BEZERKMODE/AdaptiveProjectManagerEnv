"""Train and test seeds for the generated scenarios (tasks/splits.py, plan #107)."""

import pytest

from apm_env.tasks.generator import generate_scenario_data
from apm_env.tasks.splits import SPLITS, TEST_SEEDS, TRAIN_SEEDS, split_of, split_seeds


def test_the_splits_are_disjoint():
    assert set(SPLITS) == {"train", "test"}
    assert TRAIN_SEEDS.step == TEST_SEEDS.step == 1
    overlap = range(
        max(TRAIN_SEEDS.start, TEST_SEEDS.start), min(TRAIN_SEEDS.stop, TEST_SEEDS.stop)
    )
    assert len(overlap) == 0
    assert len(TRAIN_SEEDS) > 0 and len(TEST_SEEDS) > 0
    # The last train seed and the first test seed are each in their own split only
    assert split_of(TRAIN_SEEDS[-1]) == "train" and split_of(TEST_SEEDS[0]) == "test"


def test_split_seeds_are_consecutive_seeds_of_the_split():
    assert split_seeds("train", 3) == [0, 1, 2]
    assert split_seeds("test", 3) == [TEST_SEEDS.start + i for i in range(3)]
    assert split_seeds("test", 2, offset=10) == [TEST_SEEDS.start + 10, TEST_SEEDS.start + 11]
    for split in SPLITS:
        assert all(split_of(seed) == split for seed in split_seeds(split, 50))


def test_split_of():
    assert split_of(0) == "train"
    assert split_of(TRAIN_SEEDS.stop - 1) == "train"
    assert split_of(TEST_SEEDS.start) == "test"
    assert split_of(-1) is None
    assert split_of(TEST_SEEDS.stop) is None


@pytest.mark.parametrize(
    "args",
    [("validation", 3), ("train", -1), ("test", 1, -1), ("test", len(TEST_SEEDS) + 1)],
)
def test_bad_requests_are_rejected(args):
    with pytest.raises(ValueError):
        split_seeds(*args)


def test_the_first_train_and_test_projects_differ():
    train = [generate_scenario_data(s) for s in split_seeds("train", 5)]
    test = [generate_scenario_data(s) for s in split_seeds("test", 5)]
    assert not {repr(d["tasks"]) for d in train} & {repr(d["tasks"]) for d in test}
