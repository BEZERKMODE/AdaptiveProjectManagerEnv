# Dashboard accessibility and phone layout

What the Mission Control dashboard (`apm_env/server/custom_gradio_ui.py`) does
for accessibility, how each point is checked, and what still needs a person
with a browser. The automated checks are in `tests/test_ui_accessibility.py`.

## Checked automatically (no browser)

| Point | What was done | How it is checked |
| --- | --- | --- |
| Text contrast | Every text colour (amber, cyan, green, red, primary and secondary text) meets WCAG 2.1 AA (4.5:1) on all three backgrounds. The red and the secondary text were lightened (`#FF5C6A`, `#A3ABC8`) to get there; red on the card background was 4.49:1. | The test parses the CSS variables and computes the WCAG contrast ratio for every pair. |
| No colour-only status | Burnout bars say `NN% BURNOUT (LOW / ELEVATED / HIGH)` and are `role="progressbar"` with `aria-valuenow`/`aria-valuetext`. Task-graph nodes carry the status word and `CRITICAL` in their label and use different marker shapes. Gantt bars have a fill pattern per state and a text tag (`DONE`, `WAIT`, or the progress). The score is a table of numbers. Metric cards are named groups (`aria-label="BLOCKED: 3"`). | Tests assert the words, roles and per-state patterns. |
| Labels | Every input, file upload, slider, table and chart has a label; buttons have text. The assignment table's label replaced a separate caption. | The test walks the built Gradio blocks and fails on any unlabeled component. |
| Structure | One `h1` and `h2` section headings (emoji are `aria-hidden`); the score panel is a `role="status"` region with a table caption and row/column header cells. | Tests look for the elements. |
| Keyboard and motion | A 3px amber `:focus-visible` outline; the pulsing status dot and the bar transition stop under `prefers-reduced-motion`; the decorative scanline overlay was removed. | The test looks for the CSS rules. |
| Type size | Smallest text is 12px (was 10px). | The test scans the CSS for font sizes under 11px. |
| Phone layout (about 380px) | Columns have `min_width` 280 (and the two side-by-side dropdowns 140), so Gradio's wrapping rows stack them below one another; a `max-width: 480px` media query stacks the header and reduces type and padding; the score table scrolls horizontally inside its own box instead of widening the page. | The test checks that no column is wider than 320px and that the media query exists. |

## Not checkable here: needs a manual look

A maintainer should open `/web/` (Custom tab) once and check:

1. At a 380px-wide window (browser device toolbar, iPhone SE): no horizontal
   scroll of the page, the three panels stack, the Gantt chart and dependency
   graph are readable (they can be zoomed or panned with plotly's toolbar).
2. Tab through the page with the keyboard: every control is reachable and the
   focus outline is visible.
3. With a screen reader (VoiceOver): the metric cards, burnout bars and the
   score table are read sensibly. Gradio's own widgets (dropdowns, sliders,
   data table) are only as accessible as Gradio makes them.
4. Plotly charts are images to assistive technology; the information in them
   is also available as text elsewhere (the observation text in the replay
   viewer, the score table, the log), but the Gantt and the graph themselves
   have no text alternative beyond their hover text.
5. The IBM Plex and Crimson fonts load from Google Fonts; offline, the
   browser's monospace and serif fallbacks are used.
