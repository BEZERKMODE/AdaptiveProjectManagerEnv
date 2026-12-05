"""Text rendering of observations (plan #119)."""

from apm_env.policies import HeuristicPolicy
from apm_env.render import render_text
from apm_env.server.environment import AdaptiveProjectManagerEnv
from apm_env.tasks import SHIPPED_SCENARIOS


def play(task_id: str, days: int):
    env = AdaptiveProjectManagerEnv()
    obs = env.reset(task_id=task_id)
    policy = HeuristicPolicy()
    policy.reset(0)
    for _ in range(days):
        if obs.done:
            break
        obs = env.step(policy.act(obs))
    return obs


EXPECTED_EASY_DAY_4 = """\
Day 4/12 | budget 37,000 | done 17% | critical path 25% | burnout 0.25

TASKS
id            status       pri      progress                      due   days         team
                                                                           ^
task_1        done         high     *[####################] 100%        ............
task_2        in_progress  high     *[###################.]  93%        ............ Bob
task_3        todo         medium   *[....................]   0%        ............
task_4        blocked      medium    [....................]   0%        ............
task_5        blocked      critical *[....................]   0%        ............
(* = critical path, ! = overdue)

TEAM
name                    status                  burnout             skills
Alice                   idle                    [####......]  40%  frontend,ui_design
Bob                     on task_2               [######....]  60%  backend,database
Carol                   idle                    [..........]   0%  testing,frontend
Contractor              idle                    [..........]   0%  frontend,backend,testing

EVENTS
- Contractor hired - adds flexibility but increases costs
"""


def test_snapshot_easy_after_four_days():
    assert render_text(play("easy", 4)) == EXPECTED_EASY_DAY_4


def test_render_is_deterministic():
    assert render_text(play("hard", 6)) == render_text(play("hard", 6))


def test_render_is_pure_ascii_with_all_sections():
    for task_id in SHIPPED_SCENARIOS:
        for days in (0, 5, 99):
            text = render_text(play(task_id, days))
            text.encode("ascii")  # raises on a non-ASCII character
            assert "\t" not in text and text.endswith("\n")
            for section in ("TASKS", "TEAM", "EVENTS"):
                assert section in text


def test_render_shows_tasks_team_and_events():
    obs = play("easy", 4)
    text = render_text(obs)
    for task in obs.tasks:
        assert task.id in text
    for employee in obs.employees:
        assert employee.name in text
    assert "Contractor hired" in text


def test_non_ascii_names_are_replaced():
    obs = play("easy", 0)
    obs.tasks[0].id = "téch"
    text = render_text(obs)
    text.encode("ascii")
    assert "t?ch" in text
