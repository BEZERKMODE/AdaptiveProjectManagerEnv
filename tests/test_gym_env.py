"""The Gymnasium wrapper apm_env.gym_env (plan #114); needs the ``rl`` extra."""

import re
import warnings
from typing import Dict, List, Optional, Set, Tuple

import pytest

gym = pytest.importorskip("gymnasium")
np = pytest.importorskip("numpy")

from gymnasium.utils.env_checker import check_env  # noqa: E402

from apm_env.gym_env import (  # noqa: E402
    ASSIGN_OFFSET,
    EMPLOYEE_FEATURES,
    ENV_ID,
    GLOBAL_FEATURES,
    KEEP,
    REST,
    RISK_FEATURES,
    TASK_FEATURES,
    ProjectManagerGymEnv,
)
from apm_env.models import ProjectAction  # noqa: E402
from apm_env.policies.base import CONTINGENCIES  # noqa: E402
from apm_env.server.environment import AdaptiveProjectManagerEnv  # noqa: E402
from apm_env.tasks import SHIPPED_SCENARIOS  # noqa: E402
from apm_env.tasks.splits import TEST_SEEDS, TRAIN_SEEDS  # noqa: E402

GENERATED = ("generated_easy", "generated_medium", "generated_hard", "generated_expert")


def masked_sample(env: ProjectManagerGymEnv, rng: "np.random.Generator") -> "np.ndarray":
    """A uniformly random action among those the masks allow."""
    masks = env.action_masks()
    action, offset = [], 0
    for n in env.action_space.nvec:
        allowed = np.flatnonzero(masks[offset : offset + n])
        assert allowed.size > 0
        action.append(int(rng.choice(allowed)))
        offset += n
    return np.array(action, dtype=np.int64)


def mask_blocks(env: ProjectManagerGymEnv) -> List["np.ndarray"]:
    masks, out, offset = env.action_masks(), [], 0
    for n in env.action_space.nvec:
        out.append(masks[offset : offset + n])
        offset += n
    return out


def struck_today(env: ProjectManagerGymEnv, day: int) -> Set[str]:
    """Employees an employee_unavailable event takes off work on ``day``."""
    return {
        e["employee_id"]
        for e in env.env._task_config.get("scheduled_events", [])
        if e["type"] == "employee_unavailable" and e["day"] == day
    }


def unexplained_rejections(env: ProjectManagerGymEnv, message: str, day: int) -> List[str]:
    """
    Rejections and refusals in ``message`` other than the one documented
    exception: an employee taken off work by an event at the start of the day.
    """
    struck = struck_today(env, day)
    bad = []
    for part in message.split(" | "):
        if "rejected" not in part and "refused" not in part:
            continue
        if part.startswith(("Rest rejected: ", "Assignments rejected: ")):
            entries = part.split(": ", 1)[1].split("; ")
            for entry in entries:
                m = re.fullmatch(r"(\S+?)(?:->\S+)? \((.*)\)", entry)
                if not (m and m.group(2) == "employee unavailable" and m.group(1) in struck):
                    bad.append(entry)
        else:
            bad.append(part)
    return bad


def play_masked(
    env: ProjectManagerGymEnv, seed: int, options: Optional[Dict[str, object]] = None
) -> Tuple[List["np.ndarray"], List[float], Dict[str, object]]:
    rng = np.random.default_rng(seed)
    obs, info = env.reset(seed=seed, options=options)
    observations, rewards = [obs], []
    done = False
    while not done:
        obs, reward, done, truncated, info = env.step(masked_sample(env, rng))
        assert not truncated
        assert env.observation_space.contains(obs)
        observations.append(obs)
        rewards.append(reward)
        assert unexplained_rejections(env, info["message"], info["day"]) == [], info["message"]
        assert info["dropped"] == [] or all(isinstance(d, str) for d in info["dropped"])
    return observations, rewards, info


# --------------------------------------------------------------------- spaces


@pytest.mark.parametrize("task_id", ["easy", "generated_easy"])
def test_passes_gymnasium_env_checker(task_id):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the checker's own notes (no render modes)
        check_env(ProjectManagerGymEnv(task_id), skip_render_check=True)


def test_registered_and_makeable():
    assert ENV_ID in gym.registry
    env = gym.make(ENV_ID, task_id="medium")
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    assert info["task_id"] == "medium"
    assert env.unwrapped.action_masks().shape == (int(env.action_space.nvec.sum()),)


def test_layout_matches_the_spaces():
    env = ProjectManagerGymEnv("easy", max_tasks=6, max_employees=3, max_risks=2)
    layout = env.observation_layout()
    assert list(layout) == ["global", "tasks", "employees", "skill_match", "assigned", "risks"]
    assert layout["global"][1] == (len(GLOBAL_FEATURES),)
    assert layout["tasks"][1] == (6, len(TASK_FEATURES))
    assert layout["employees"][1] == (3, len(EMPLOYEE_FEATURES))
    assert layout["skill_match"][1] == (3, 6)
    assert layout["risks"][1] == (2, len(RISK_FEATURES))
    end = max(start + int(np.prod(shape)) for start, shape in layout.values())
    assert env.observation_space.shape == (end,)
    assert list(env.action_space.nvec) == [ASSIGN_OFFSET + 6] * 3 + [len(CONTINGENCIES), 7, 3, 2]


def test_observation_encodes_the_project():
    env = ProjectManagerGymEnv("easy")
    obs, _ = env.reset(seed=0)
    parts = env.split_observation(obs)
    project = env.observation
    n_tasks, n_emps = len(project.tasks), len(project.employees)
    present = TASK_FEATURES.index("present")
    assert parts["tasks"][:n_tasks, present].tolist() == [1.0] * n_tasks
    assert not parts["tasks"][n_tasks:].any()  # padding is all zeros
    assert parts["employees"][:n_emps, 0].tolist() == [1.0] * n_emps
    assert not parts["employees"][n_emps:].any()
    days_remaining = parts["global"][GLOBAL_FEATURES.index("days_remaining")]
    assert days_remaining == pytest.approx(1.0)
    # skill_match is 1 where the employee has the task's exact skill
    for i, emp in enumerate(project.employees):
        for j, task in enumerate(project.tasks):
            if task.required_skill in emp.skills and not emp.skill_levels:
                assert parts["skill_match"][i, j] == 1.0


def test_too_many_tasks_warn_once():
    env = ProjectManagerGymEnv("hard", max_tasks=4)
    with pytest.warns(UserWarning, match="more tasks"):
        env.reset(seed=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        env.step(np.zeros(len(env.action_space.nvec), dtype=np.int64))


def test_rejects_unknown_scenarios_and_splits():
    with pytest.raises(ValueError):
        ProjectManagerGymEnv("no_such_task")
    with pytest.raises(ValueError):
        ProjectManagerGymEnv("easy", split="validation")
    with pytest.raises(ValueError):
        ProjectManagerGymEnv("easy", render_mode="human")


# ---------------------------------------------------------------- scenarios


def test_generated_scenarios_draw_seeds_from_the_split():
    train = ProjectManagerGymEnv("generated_easy")
    seeds = {train.reset(seed=s)[1]["scenario_seed"] for s in range(5)}
    assert len(seeds) == 5 and all(s in TRAIN_SEEDS for s in seeds)
    test = ProjectManagerGymEnv("generated_easy", split="test")
    assert test.reset(seed=0)[1]["scenario_seed"] in TEST_SEEDS


def test_fixed_scenarios_have_no_scenario_seed_and_do_not_warn():
    env = ProjectManagerGymEnv("medium")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, info = env.reset(seed=3)
    assert info["scenario_seed"] is None


def test_options_pick_the_scenario():
    env = ProjectManagerGymEnv(["easy", "medium"])
    _, info = env.reset(seed=0, options={"task_id": "generated_hard", "scenario_seed": 42})
    assert (info["task_id"], info["scenario_seed"]) == ("generated_hard", 42)
    drawn = {env.reset(seed=s)[1]["task_id"] for s in range(20)}
    assert drawn == {"easy", "medium"}


def test_deterministic_under_a_fixed_seed():
    a = play_masked(ProjectManagerGymEnv("generated_medium"), seed=7)
    b = play_masked(ProjectManagerGymEnv("generated_medium"), seed=7)
    assert len(a[0]) == len(b[0])
    for x, y in zip(a[0], b[0]):
        np.testing.assert_array_equal(x, y)
    assert a[1] == b[1]
    assert a[2]["final_score"] == b[2]["final_score"]


# ------------------------------------------------------------ reward and info


def test_reward_and_info_come_from_the_environment():
    gym_env = ProjectManagerGymEnv("medium")
    raw = AdaptiveProjectManagerEnv()
    raw_obs = raw.reset(task_id="medium")
    gym_env.reset(seed=0)
    rng = np.random.default_rng(0)
    done = False
    while not done:
        action = masked_sample(gym_env, rng)
        project_action, _ = gym_env.decode_action(action)
        _, reward, done, _, info = gym_env.step(action)
        raw_obs = raw.step(project_action)
        assert reward == raw_obs.reward
        assert info["raw_reward"] == raw_obs.raw_reward
        assert info["reward_breakdown"] == raw_obs.reward_breakdown
        assert done == raw_obs.done
    assert info["final_score"] == raw_obs.final_score is not None
    assert info["scoring_version"] == raw_obs.scoring_version


def test_decode_maps_slots_to_ids():
    env = ProjectManagerGymEnv("easy")
    env.reset(seed=0)
    project = env.observation
    action = np.zeros(len(env.action_space.nvec), dtype=np.int64)
    action[0] = ASSIGN_OFFSET + 0
    action[1] = REST
    action[env.max_employees] = CONTINGENCIES.index("request_overtime")
    action[env.max_employees + 1] = 1 + 2  # escalate task slot 2
    action[env.max_employees - 1] = ASSIGN_OFFSET  # a padded employee slot: ignored
    decoded, dropped = env.decode_action(action)
    assert decoded == ProjectAction(
        assignments=[{"employee_id": project.employees[0].id, "task_id": project.tasks[0].id}],
        rest=[project.employees[1].id],
        contingency_action="request_overtime",
        reprioritized_tasks=[project.tasks[2].id],
    )
    assert dropped == []


def test_conflicting_choices_are_dropped():
    env = ProjectManagerGymEnv("medium")
    env.reset(seed=0)
    project = env.observation
    low = next(j for j, t in enumerate(project.tasks) if t.priority == "low")
    action = np.zeros(len(env.action_space.nvec), dtype=np.int64)
    action[0] = ASSIGN_OFFSET + low
    action[env.max_employees] = CONTINGENCIES.index("defer_low_priority_work")
    action[env.max_employees + 1] = 1 + low
    decoded, dropped = env.decode_action(action)
    assert decoded.assignments == [] and decoded.reprioritized_tasks == []
    assert len(dropped) == 2


# --------------------------------------------------------------------- masks


def test_masks_cover_padding_unavailable_and_resolved():
    env = ProjectManagerGymEnv("easy")
    env.reset(seed=0)
    blocks = mask_blocks(env)
    project = env.observation
    for i in range(len(project.employees), env.max_employees):
        assert blocks[i].tolist() == [True] + [False] * (len(blocks[i]) - 1)
    # Padded task slots are never assignable or escalatable
    for i in range(env.max_employees):
        assert not blocks[i][ASSIGN_OFFSET + len(project.tasks) :].any()
    escalation = blocks[env.max_employees + 1]
    assert not escalation[1 + len(project.tasks) :].any()
    # Blocked tasks (unfinished dependencies) aren't assignable
    for j, task in enumerate(project.tasks):
        if task.status == "blocked":
            assert not any(blocks[i][ASSIGN_OFFSET + j] for i in range(env.max_employees))

    # Make the first employee unavailable: only KEEP is left
    env.env.get_project_state().employees[0].available = False
    env._obs = env.env._create_observation()
    assert mask_blocks(env)[0].tolist() == [True] + [False] * (len(blocks[0]) - 1)


def test_used_contingencies_and_disabled_mechanics_are_masked():
    env = ProjectManagerGymEnv("easy")
    env.reset(seed=0)
    c = env.max_employees
    blocks = mask_blocks(env)
    assert blocks[c].all()
    assert blocks[c + 2].tolist() == [True] + [False] * env.max_risks  # no risk mitigation
    assert blocks[c + 3].tolist() == [True, False]  # no contractor release
    action = np.zeros(len(env.action_space.nvec), dtype=np.int64)
    action[c] = CONTINGENCIES.index("hire_contractor")
    env.step(action)
    action[c] = CONTINGENCIES.index("request_emergency_funding")
    env.step(action)
    action[c] = CONTINGENCIES.index("defer_low_priority_work")
    env.step(action)
    contingency = mask_blocks(env)[c]
    assert contingency.tolist() == [True, True, False, False, False]


def test_escalation_can_be_switched_off():
    env = ProjectManagerGymEnv("easy", escalation=False)
    env.reset(seed=0)
    assert mask_blocks(env)[env.max_employees + 1].tolist() == [True] + [False] * env.max_tasks


@pytest.mark.parametrize("task_id", [*SHIPPED_SCENARIOS, *GENERATED])
def test_masked_actions_are_never_rejected(task_id):
    """Every masked-valid action is accepted, except an employee an event just took away."""
    env = ProjectManagerGymEnv(task_id)
    for seed in range(3):
        play_masked(env, seed=seed)


@pytest.mark.parametrize("task_id", ["medium", "hard", "generated_hard"])
def test_masked_actions_with_optional_mechanics(task_id):
    """The same with risk mitigation, contractor release and weekends turned on."""
    env = ProjectManagerGymEnv(task_id)
    env.env.RISK_MITIGATION = True
    env.env.CONTRACTOR_RELEASE = True
    env.env.WEEKENDS = True
    used_mitigation = used_release = False
    for seed in range(6):
        rng = np.random.default_rng(seed)
        env.reset(seed=seed)
        done = False
        while not done:
            action = masked_sample(env, rng)
            decoded, _ = env.decode_action(action)
            used_mitigation |= bool(decoded.mitigate_risks)
            used_release |= decoded.release_contractor
            _, _, done, _, info = env.step(action)
            assert unexplained_rejections(env, info["message"], info["day"]) == [], info["message"]
    assert used_mitigation and used_release


def test_masked_actions_under_partial_observability():
    env = ProjectManagerGymEnv("hard")
    env.env.PARTIAL_OBSERVABILITY = True
    env.env.RISK_MITIGATION = True
    for seed in range(3):
        play_masked(env, seed=seed)


def test_keep_and_none_are_always_allowed():
    env = ProjectManagerGymEnv("hard")
    rng = np.random.default_rng(1)
    env.reset(seed=1)
    done = False
    while not done:
        blocks = mask_blocks(env)
        assert all(block[KEEP] for block in blocks)
        _, _, done, _, _ = env.step(masked_sample(env, rng))


# ---------------------------------------------------------------- vector env (#115)


def test_make_vec_env_shapes_and_masks():
    from apm_env.gym_env import make_vec_env, vec_action_masks

    vec = make_vec_env(3, scenario="easy")
    try:
        obs, _ = vec.reset(seed=0)
        single = ProjectManagerGymEnv("easy")
        assert obs.shape == (3, *single.observation_space.shape)
        assert vec.action_space.shape == (3, len(single.action_space.nvec))
        masks = vec_action_masks(vec)
        assert masks.shape == (3, int(single.action_space.nvec.sum()))
        assert masks.dtype == np.bool_
        obs, reward, term, trunc, _ = vec.step(np.zeros(vec.action_space.shape, dtype=np.int64))
        assert obs.shape[0] == reward.shape[0] == term.shape[0] == trunc.shape[0] == 3
    finally:
        vec.close()


def test_make_vec_env_is_deterministic_and_masks_match_each_copy():
    from apm_env.gym_env import make_vec_env, vec_action_masks

    def rollout():
        vec = make_vec_env(2, scenario="generated_easy")
        try:
            obs, info = vec.reset(seed=5)
            seeds = list(info["scenario_seed"])
            rng = np.random.default_rng(0)
            trace = [obs.copy()]
            for _ in range(5):
                masks = vec_action_masks(vec)
                actions = []
                for row in masks:
                    act, offset = [], 0
                    for n in vec.single_action_space.nvec:
                        act.append(int(rng.choice(np.flatnonzero(row[offset : offset + n]))))
                        offset += n
                    actions.append(act)
                obs, *_ = vec.step(np.array(actions, dtype=np.int64))
                trace.append(obs.copy())
            return seeds, trace
        finally:
            vec.close()

    seeds_a, trace_a = rollout()
    seeds_b, trace_b = rollout()
    assert seeds_a == seeds_b and seeds_a[0] != seeds_a[1]
    for a, b in zip(trace_a, trace_b):
        assert np.array_equal(a, b)

    # Each copy's mask equals a standalone env's under the same seed
    vec = make_vec_env(2, scenario="generated_easy")
    try:
        vec.reset(seed=5)
        stacked = vec_action_masks(vec)
    finally:
        vec.close()
    for k in range(2):
        env = ProjectManagerGymEnv("generated_easy")
        env.reset(seed=5 + k)
        assert np.array_equal(stacked[k], env.action_masks())


def test_make_vec_env_async_matches_sync():
    from apm_env.gym_env import make_vec_env

    outs = []
    for async_ in (False, True):
        vec = make_vec_env(2, scenario="easy", async_=async_)
        try:
            obs, _ = vec.reset(seed=1)
            obs2, *_ = vec.step(np.zeros(vec.action_space.shape, dtype=np.int64))
            outs.append((obs, obs2))
        finally:
            vec.close()
    assert np.array_equal(outs[0][0], outs[1][0])
    assert np.array_equal(outs[0][1], outs[1][1])


def test_make_vec_env_validates():
    from apm_env.gym_env import make_vec_env

    with pytest.raises(ValueError):
        make_vec_env(0)
    with pytest.raises(Exception):
        make_vec_env(2, scenario="nope")


def test_ansi_render_mode():
    env = ProjectManagerGymEnv("easy", render_mode="ansi")
    env.reset(seed=0)
    text = env.render()
    assert isinstance(text, str) and "TASKS" in text
    text.encode("ascii")
    env.step(np.zeros(env.action_space.shape, dtype=np.int64))
    assert env.render() != text
    assert ProjectManagerGymEnv("easy").render() is None
