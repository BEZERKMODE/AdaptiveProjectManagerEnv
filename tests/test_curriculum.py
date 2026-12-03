"""The expert preset and the curriculum (plan #112)."""

import json
import statistics
from functools import lru_cache

import pytest

from apm_env.policies import HeuristicPolicy, IdlePolicy, run_episode
from apm_env.tasks import SHIPPED_SCENARIOS, TASK_REGISTRY, is_seeded
from apm_env.tasks.curriculum import CURRICULUM, curriculum_task_ids, stage_of
from apm_env.tasks.generator import DIFFICULTIES, generate_scenario, settings_for
from apm_env.tasks.splits import split_seeds
from scripts import evaluate

# Held-out projects the generated entries are averaged over
PROJECTS = split_seeds("test", 10)


@lru_cache(maxsize=None)
def _heuristic_mean(task_id: str) -> float:
    if is_seeded(TASK_REGISTRY[task_id]):
        scores = [
            run_episode(HeuristicPolicy(), task_id, scenario_seed=s).final_score for s in PROJECTS
        ]
        return statistics.fmean(scores)
    return run_episode(HeuristicPolicy(), task_id).final_score


def test_the_curriculum_covers_every_scenario_and_preset_once():
    ids = curriculum_task_ids()
    assert len(ids) == len(set(ids))
    generated = {f"generated_{d}" for d in DIFFICULTIES}
    assert set(ids) == set(SHIPPED_SCENARIOS) | generated
    assert [stage.name for stage in CURRICULUM] == ["easy", "medium", "hard", "expert"]
    assert ids[-1] == "generated_expert"
    assert stage_of("hard") == "hard"
    with pytest.raises(ValueError):
        stage_of("startup_mvp_crunch")  # aliases are not listed


def test_heuristic_score_is_non_increasing_from_stage_to_stage():
    means = [statistics.fmean(_heuristic_mean(t) for t in stage.task_ids) for stage in CURRICULUM]
    assert means == sorted(means, reverse=True), means
    # And clearly so: each stage is at least 0.03 below the one before
    for easier, harder in zip(means, means[1:]):
        assert easier - harder >= 0.03, means


@pytest.mark.parametrize("stage", CURRICULUM, ids=lambda s: s.name)
def test_within_a_stage_entries_are_ordered_by_heuristic_score(stage):
    fixed = [t for t in stage.task_ids if not is_seeded(TASK_REGISTRY[t])]
    scores = [_heuristic_mean(t) for t in fixed]
    assert scores == sorted(scores, reverse=True), dict(zip(fixed, scores))


def test_expert_is_clearly_harder_than_hard():
    assert _heuristic_mean("generated_expert") < _heuristic_mean("generated_hard") - 0.1
    # Below every hard-stage average, though still above idling
    idle = statistics.fmean(
        run_episode(IdlePolicy(), "generated_expert", scenario_seed=s).final_score for s in PROJECTS
    )
    assert idle < _heuristic_mean("generated_expert")


def test_the_expert_preset_turns_every_knob_past_hard():
    for seed in range(20):
        hard = settings_for("hard", seed)
        expert = settings_for("expert", seed)
        assert expert.num_tasks > hard.num_tasks
        assert expert.num_employees >= hard.num_employees
        assert expert.dependency_density > hard.dependency_density
        assert expert.disruptions > hard.disruptions
        assert expert.slack < hard.slack
        assert expert.budget_margin < hard.budget_margin
        assert expert.technical_debt


def test_expert_projects_have_juniors_and_the_extra_mechanics():
    config = generate_scenario(seed=3, difficulty="expert")
    juniors = [e for e in config["employees"] if e.skill_levels]
    assert len(juniors) == round(0.5 * len(config["employees"]))
    for emp in juniors:
        assert emp.skill_levels == {s: 0.6 for s in emp.skills}
    assert config["sim_config"] == {
        "technical_debt": True,
        "communication_overhead": 0.02,
        "contractor_lead_time": 2,
    }


def test_juniors_lengthen_the_deadline_estimate():
    plain = generate_scenario(seed=3, difficulty="hard", num_employees=6)
    juniors = generate_scenario(seed=3, difficulty="hard", num_employees=6, junior_share=0.5)
    assert juniors["total_days"] > plain["total_days"]
    assert [t.id for t in juniors["tasks"]] == [t.id for t in plain["tasks"]]


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"junior_share": 1.5}, "junior_share"),
        ({"junior_level": 0.0}, "junior_level"),
        ({"communication_overhead": 0.5}, "communication_overhead"),
        ({"contractor_lead_time": 9}, "contractor_lead_time"),
    ],
)
def test_bad_expert_knobs_are_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        generate_scenario(seed=0, difficulty="hard", **kwargs)


def test_evaluate_curriculum_reports_each_stage(tmp_path, capsys):
    assert (
        evaluate.main(
            ["--curriculum", "--policies", "heuristic", "--n", "2", "--output-dir", str(tmp_path)]
        )
        == 0
    )
    out = capsys.readouterr().out
    for stage in CURRICULUM:
        assert f"heuristic    {stage.name}" in out
    data = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert data["meta"]["scenarios"] == curriculum_task_ids()
    assert data["meta"]["split"] == "test"
    stages = data["meta"]["curriculum"]["summary"]
    assert [row["stage"] for row in stages] == [stage.name for stage in CURRICULUM]
    played = {(ep["task_id"], ep["scenario_seed"]) for ep in data["episodes"]}
    assert ("generated_expert", split_seeds("test", 2)[1]) in played
    assert ("hard", None) in played


def test_evaluate_curriculum_rejects_scenarios(tmp_path):
    with pytest.raises(SystemExit):
        evaluate.main(["--curriculum", "--scenarios", "easy", "--output-dir", str(tmp_path)])
