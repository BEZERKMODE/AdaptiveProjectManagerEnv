"""Accessibility and phone-layout checks of the dashboard (plan #125).

These are the checks that need no browser; docs/ACCESSIBILITY.md lists what
still wants a manual look.
"""

import re

import gradio as gr
import pytest

from apm_env.server.custom_gradio_ui import CUSTOM_CSS, build_gradio_ui, format_burnout_html
from apm_env.server.ui_core import (
    GANTT_STATES,
    burnout_level,
    default_observation,
    metric_card,
    score_html,
)

PALETTE = dict(re.findall(r"--([\w-]+):\s*(#[0-9A-Fa-f]{6});", CUSTOM_CSS))
BACKGROUNDS = ("bg-dark", "bg-panel", "bg-card")
TEXT_COLOURS = ("amber", "cyan", "green", "red", "text-primary", "text-secondary")
AA_NORMAL_TEXT = 4.5  # WCAG 2.1 success criterion 1.4.3


def _luminance(colour):
    channels = [int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    r, g, b = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a, b):
    hi, lo = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


@pytest.mark.parametrize("background", BACKGROUNDS)
@pytest.mark.parametrize("text", TEXT_COLOURS)
def test_text_colours_meet_wcag_aa_on_every_background(text, background):
    assert contrast(PALETTE[text], PALETTE[background]) >= AA_NORMAL_TEXT


def test_gantt_state_colours_are_distinguishable_without_colour():
    patterns = [pattern for _, _, pattern, _ in GANTT_STATES.values()]
    assert len(set(patterns)) == len(patterns)  # each state has its own fill pattern


def test_css_has_the_phone_layout_focus_and_motion_rules():
    assert re.search(r"@media \(max-width: 480px\)", CUSTOM_CSS)
    assert ":focus-visible" in CUSTOM_CSS
    assert "prefers-reduced-motion: reduce" in CUSTOM_CSS
    assert "::after" not in CUSTOM_CSS  # the scanline overlay hurt legibility


def test_font_sizes_are_at_least_11px():
    sizes = [int(px) for px in re.findall(r"font-size:\s*(\d+)px", CUSTOM_CSS)]
    assert min(sizes) >= 11


def _components(demo):
    return [b for b in demo.blocks.values() if isinstance(b, gr.components.Component)]


def test_every_input_and_chart_has_a_label():
    unlabeled = [
        type(c).__name__
        for c in _components(build_gradio_ui())
        if isinstance(
            c,
            (
                gr.Dropdown,
                gr.Number,
                gr.Checkbox,
                gr.File,
                gr.Slider,
                gr.Textbox,
                gr.Dataframe,
                gr.Plot,
                gr.JSON,
            ),
        )
        and not (c.label or "").strip()
    ]
    assert unlabeled == []


def test_buttons_have_text():
    buttons = [c for c in _components(build_gradio_ui()) if isinstance(c, gr.Button)]
    assert buttons and all((b.value or "").strip() for b in buttons)


def test_columns_stack_on_a_phone():
    """A column no wider than the viewport minus padding wraps below its neighbour at 380px."""
    demo = build_gradio_ui()
    columns = [b for b in demo.blocks.values() if isinstance(b, gr.Column)]
    assert columns and all(c.min_width <= 320 for c in columns)


@pytest.mark.parametrize("burnout, word", [(0.1, "LOW"), (0.5, "ELEVATED"), (0.9, "HIGH")])
def test_burnout_meter_states_its_level_in_words(burnout, word):
    assert burnout_level(burnout) == word
    html = format_burnout_html("emp_1", burnout)
    assert f"({word})" in html and 'role="progressbar"' in html
    assert f'aria-valuenow="{int(burnout * 100)}"' in html and 'aria-label="emp_1 burnout"' in html


def test_metric_cards_are_named_groups_whose_colour_is_decoration():
    html = metric_card("BLOCKED", "3", color="amber")
    assert 'role="group"' in html and 'aria-label="BLOCKED: 3"' in html
    assert ">BLOCKED<" in html and ">3<" in html


def test_panels_use_headings_and_live_regions():
    html = " ".join(str(getattr(c, "value", "")) for c in _components(build_gradio_ui()))
    assert "<h1" in html and "<h2" in html
    assert 'role="status"' in score_html(None)


def test_score_table_has_captions_and_header_cells():
    obs = default_observation("easy")
    assert obs  # a scenario exists to score
    from apm_env.server.environment import AdaptiveProjectManagerEnv
    from apm_env.server.ui_core import score_breakdown

    env = AdaptiveProjectManagerEnv()
    env.reset(task_id="easy")
    html = score_html(score_breakdown(env.get_project_state(), {"final_score": 0.5}))
    assert "<caption>" in html and 'scope="col"' in html and "scope='row'" in html
