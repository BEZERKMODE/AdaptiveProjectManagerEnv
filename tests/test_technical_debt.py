"""Technical debt is a scenario setting, so aliases play like their canonical ids.

It used to run only when the task id was "medium" or "hard", so the aliases
startup_mvp_crunch / enterprise_migration_crisis, the later scenarios and the
generated ones never had it. Now a scenario turns it on with
``sim_config: {technical_debt: true}`` (SimConfig.technical_debt).
"""

from collections import defaultdict
from typing import Dict, List, Tuple

import pytest

from apm_env.policies import make_policy
from apm_env.server.environment import AdaptiveProjectManagerEnv
from apm_env.tasks import TASK_REGISTRY, is_seeded
from apm_env.tasks.generator import DIFFICULTIES, generate_scenario


def _alias_groups() -> List[Tuple[str, ...]]:
    """Task ids that share a registry entry (an alias and its canonical id)."""
    groups: Dict[int, List[str]] = defaultdict(list)
    for task_id, loader in TASK_REGISTRY.items():
        groups[id(loader)].append(task_id)
    return [tuple(ids) for ids in groups.values() if len(ids) > 1]


ALIAS_GROUPS = _alias_groups()


def _play(task_id: str, policy_name: str, seed: int):
    """Messages, rewards and final score of one episode."""
    env = AdaptiveProjectManagerEnv()
    loader = TASK_REGISTRY[task_id]
    obs = env.reset(task_id=task_id, seed=3) if is_seeded(loader) else env.reset(task_id=task_id)
    policy = make_policy(policy_name)
    policy.reset(seed)
    trace = []
    while not obs.done:
        obs = env.step(policy.act(obs))
        trace.append((obs.message, obs.reward))
    return trace, obs.final_score, env.TECHNICAL_DEBT


def test_every_alias_group_is_covered():
    flat = {task_id for group in ALIAS_GROUPS for task_id in group}
    assert {"medium", "startup_mvp_crunch", "hard", "enterprise_migration_crisis"} <= flat
    assert {"generated", "generated_medium"} <= flat


@pytest.mark.parametrize("group", ALIAS_GROUPS, ids=lambda g: "=".join(g))
def test_aliases_play_exactly_like_their_canonical_id(monkeypatch, group):
    # Every solo completion spawns a bug where technical debt is on, so the
    # mechanic shows up in these short episodes.
    monkeypatch.setattr(AdaptiveProjectManagerEnv, "TECH_DEBT_QUALITY_THRESHOLD", 2.0)
    for policy_name, seed in (("heuristic", 0), ("random", 0), ("random", 1)):
        runs = [_play(task_id, policy_name, seed) for task_id in group]
        for task_id, run in zip(group[1:], runs[1:]):
            assert run == runs[0], (task_id, group[0], policy_name, seed)


@pytest.mark.parametrize("task_id", ["startup_mvp_crunch", "enterprise_migration_crisis"])
def test_aliases_of_medium_and_hard_get_technical_debt(monkeypatch, task_id):
    monkeypatch.setattr(AdaptiveProjectManagerEnv, "TECH_DEBT_QUALITY_THRESHOLD", 2.0)
    trace, _, technical_debt = _play(task_id, "heuristic", 0)
    assert technical_debt
    assert any("TECH DEBT: Bug discovered" in message for message, _ in trace)


@pytest.mark.parametrize("task_id", ["easy", "small_web_launch", "open_source_release"])
def test_easy_tier_scenarios_have_no_technical_debt(monkeypatch, task_id):
    monkeypatch.setattr(AdaptiveProjectManagerEnv, "TECH_DEBT_QUALITY_THRESHOLD", 2.0)
    trace, _, technical_debt = _play(task_id, "heuristic", 0)
    assert not technical_debt
    assert not any("TECH DEBT" in message for message, _ in trace)


@pytest.mark.parametrize("difficulty", sorted(DIFFICULTIES))
def test_generator_presets_turn_technical_debt_on_above_easy(difficulty):
    config = generate_scenario(seed=5, difficulty=difficulty)
    expected = difficulty != "easy"
    assert config.get("sim_config", {}).get("technical_debt", False) is expected


def test_generator_technical_debt_can_be_overridden():
    assert "sim_config" not in generate_scenario(seed=5, difficulty="hard", technical_debt=False)
    config = generate_scenario(seed=5, difficulty="easy", technical_debt=True)
    assert config["sim_config"] == {"technical_debt": True}
    with pytest.raises(ValueError, match="technical_debt"):
        generate_scenario(seed=5, difficulty="easy", technical_debt="yes")


def test_technical_debt_is_validated():
    from apm_env.tasks.sim_config import SimConfig

    with pytest.raises(ValueError):
        SimConfig.overrides({"technical_debt": "yes"})
