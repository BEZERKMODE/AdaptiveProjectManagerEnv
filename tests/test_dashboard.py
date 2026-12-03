"""One dashboard: the Gradio UI. /dashboard only redirects to it (plan #123)."""

import asyncio

from fastapi.testclient import TestClient

from apm_env.server.app import DASHBOARD_URL, build_app
from apm_env.server.ui_core import (
    GENERATED_PRESETS,
    LocalManager,
    default_observation,
    is_generated,
    reset_kwargs,
    scenario_choices,
)
from apm_env.tasks import SHIPPED_SCENARIOS, TASK_REGISTRY


def test_dashboard_redirects_to_the_gradio_ui():
    client = TestClient(build_app())
    response = client.get("/dashboard", follow_redirects=False)
    assert response.status_code == 307
    assert response.headers["location"] == DASHBOARD_URL == "/web/"


def test_gradio_ui_is_served_where_dashboard_redirects():
    response = TestClient(build_app()).get("/dashboard", follow_redirects=True)
    assert response.status_code == 200
    assert "<html" in response.text.lower()


def test_static_page_is_gone():
    from pathlib import Path

    import apm_env.server as server

    assert not (Path(server.__file__).parent / "static").exists()


def test_scenario_choices_list_every_shipped_scenario_and_generated_preset():
    values = [value for _, value in scenario_choices()]
    assert values == [*SHIPPED_SCENARIOS, *GENERATED_PRESETS]
    assert set(values) <= set(TASK_REGISTRY)
    assert {"generated_easy", "generated_expert"} <= set(GENERATED_PRESETS)


def test_seed_only_goes_to_generated_presets():
    assert reset_kwargs("easy", 5) == {"task_id": "easy"}
    assert reset_kwargs("generated_hard", 5) == {"task_id": "generated_hard", "seed": 5}
    assert reset_kwargs("generated_hard", None) == {"task_id": "generated_hard"}
    assert is_generated("generated_easy") and not is_generated("hard")


def test_default_observation_is_a_real_reset_not_a_placeholder():
    for task_id in SHIPPED_SCENARIOS:
        obs = default_observation(task_id)
        task = TASK_REGISTRY[task_id]()
        assert obs["day"] == 0
        assert obs["days_remaining"] == task["total_days"]
        assert obs["budget_remaining"] == task["budget_total"]
        assert obs["tasks"] and obs["employees"]


def test_default_observation_follows_the_seed_of_generated_presets():
    a = default_observation("generated_medium", 1)
    b = default_observation("generated_medium", 1)
    c = default_observation("generated_medium", 2)
    assert a == b
    assert [t["id"] for t in a["tasks"]] != [t["id"] for t in c["tasks"]] or a != c


def test_local_manager_runs_a_multi_step_episode():
    async def play():
        manager = LocalManager()
        first = await manager.reset_environment({"task_id": "easy"})
        return first, await manager.step_environment({"assignments": []})

    first, second = asyncio.run(play())
    assert first["observation"]["day"] == 0
    assert second["observation"]["day"] == 1


def _handlers(demo):
    return {fn.fn.__name__: fn.fn for fn in demo.fns.values() if fn.fn is not None}


def test_gradio_ui_plays_several_days_without_a_web_manager():
    from apm_env.server.custom_gradio_ui import build_gradio_ui

    handlers = _handlers(build_gradio_ui())
    obs, history = asyncio.run(handlers["reset_env"]("easy", 0, []))
    assert obs["day"] == 0
    for day in (1, 2):
        obs, history = asyncio.run(
            handlers["execute_day_cycle"]([], "none", [], "easy", 0, obs, history)
        )
        assert obs["day"] == day
    assert len(history) == 3


def test_gradio_ui_previews_the_real_first_observation():
    from apm_env.server.custom_gradio_ui import build_gradio_ui

    preview = _handlers(build_gradio_ui())["preview_scenario"]("hard", 0)
    assert f">{TASK_REGISTRY['hard']()['total_days']}<" in preview[1]
