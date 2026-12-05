"""
Mission Control Dashboard for Adaptive Project Manager.

A high-fidelity, NASA-inspired interface built with Gradio Blocks and custom CSS.
Overlays CRT scanlines, uses IBM Plex Mono typography, and features dynamic status meters.
"""

from typing import Any, Dict, List

import gradio as gr
import pandas as pd
import plotly.graph_objects as go

from .ui_core import (
    DEFAULT_SCENARIO,
    LocalManager,
    ReplayError,
    build_action_data,
    burnout_level,
    cuttable_tasks,
    default_observation,
    dependency_figure,
    gantt_figure,
    is_generated,
    list_trajectory_files,
    load_replay,
    metric_card,
    replay_frame,
    replay_summary,
    reset_kwargs,
    scenario_choices,
    scenario_options,
    score_breakdown,
    score_html,
    snapshot,
)

# ============================================================================
# CSS DESIGN SYSTEM
# ============================================================================

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Crimson+Pro:wght@700&display=swap');

:root {
    --amber: #FFB84D;
    --cyan: #00D9FF;
    --green: #00FF88;
    --red: #FF5C6A;
    --bg-dark: #0A0E1A;
    --bg-panel: #151B2D;
    --bg-card: #1E2738;
    --text-primary: #E8EAF0;
    --text-secondary: #A3ABC8;
    --border: #2A3447;
}

.gradio-container {
    background-color: var(--bg-dark) !important;
    font-family: 'IBM Plex Mono', monospace !important;
    color: var(--text-primary) !important;
}

.mc-header {
    background: var(--bg-panel);
    border-bottom: 2px solid var(--amber);
    padding: 15px 30px;
    margin-bottom: 20px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    box-shadow: 0 4px 20px rgba(0,0,0,0.5);
}

.mc-title {
    font-family: 'Crimson Pro', serif !important;
    font-size: 24px !important;
    font-weight: 700 !important;
    color: var(--amber) !important;
    text-transform: uppercase;
    letter-spacing: 2px;
}

.status-dot {
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: var(--green);
    box-shadow: 0 0 10px var(--green);
    animation: pulse 2s infinite;
    margin-right: 10px;
}

@keyframes pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.4; transform: scale(0.8); }
}

.panel-title {
    font-family: 'Crimson Pro', serif !important;
    font-size: 14px !important;
    font-weight: 700 !important;
    color: var(--cyan);
    text-transform: uppercase;
    letter-spacing: 2px;
    margin-bottom: 15px;
    border-left: 3px solid var(--cyan);
    padding-left: 10px;
}

.metric-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    padding: 15px;
    border-radius: 4px;
    text-align: center;
}

.metric-label {
    font-size: 12px;
    color: var(--text-secondary);
    text-transform: uppercase;
    margin-bottom: 5px;
}

.metric-value {
    font-size: 24px;
    font-weight: 600;
    color: var(--amber);
}

.progress-bar-bg {
    width: 100%;
    height: 8px;
    background: #000;
    border-radius: 4px;
    overflow: hidden;
    margin-top: 5px;
}

.progress-bar-fill {
    height: 100%;
    background: linear-gradient(90deg, var(--green), var(--cyan));
    transition: width 0.5s ease-in-out;
}

.event-log {
    font-size: 12px;
    line-height: 1.4;
    color: var(--text-primary);
    max-height: 300px;
    overflow-y: auto;
    padding: 10px;
    background: rgba(0,0,0,0.3);
    border: 1px solid var(--border);
    border-radius: 4px;
}

.log-entry {
    margin-bottom: 8px;
    border-left: 2px solid var(--cyan);
    padding-left: 8px;
}

.log-day {
    color: var(--cyan);
    font-weight: 600;
    margin-right: 5px;
}

button.primary-btn {
    background: linear-gradient(135deg, var(--amber) 0%, #FF8C42 100%) !important;
    color: var(--bg-dark) !important;
    font-weight: 700 !important;
    border: none !important;
}

button.secondary-btn {
    background: transparent !important;
    color: var(--cyan) !important;
    border: 1px solid var(--cyan) !important;
}

.score-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 12px;
    margin-top: 12px;
}

.score-table { width: 100%; border-collapse: collapse; font-size: 12px; }
.score-table caption { text-align: left; color: var(--text-secondary); padding-bottom: 4px; }
.score-table th, .score-table td { padding: 4px 6px; border-bottom: 1px solid var(--border); text-align: right; }
.score-table th[scope="row"], .score-table th[scope="col"]:first-child { text-align: left; }

.score-wrap { overflow-x: auto; }

/* Keyboard focus is always visible */
button:focus-visible, input:focus-visible, select:focus-visible, textarea:focus-visible,
[role="combobox"]:focus-visible, [role="listbox"]:focus-visible, summary:focus-visible {
    outline: 3px solid var(--amber) !important;
    outline-offset: 2px;
}

/* No motion for people who ask for none */
@media (prefers-reduced-motion: reduce) {
    .status-dot { animation: none; }
    .progress-bar-fill { transition: none; }
}

/* Phone layout (about 380px wide): stack the header, shrink type and padding */
@media (max-width: 480px) {
    .mc-header { flex-direction: column; align-items: flex-start; gap: 8px; padding: 10px 12px; }
    .mc-title { font-size: 18px !important; letter-spacing: 1px; }
    .metric-card { padding: 8px; }
    .metric-value { font-size: 18px; }
    .event-log { max-height: 200px; }
    .score-table { font-size: 11px; }
    .score-table th, .score-table td { padding: 3px 4px; }
}

.gradio-dropdown label, .gradio-textbox label, .gradio-checkboxgroup label {
    color: var(--cyan) !important;
    font-size: 12px !important;
    text-transform: uppercase !important;
}

.gradio-dropdown, .gradio-textbox, .gradio-checkboxgroup {
    background: var(--bg-card) !important;
}
"""

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================


def format_burnout_html(name, value):
    percent = int(value * 100)
    color = "var(--green)"
    if percent > 70:
        color = "var(--red)"
    elif percent > 40:
        color = "var(--amber)"

    level = burnout_level(value)
    return f"""
    <div style="margin-bottom: 12px;">
        <div style="display: flex; justify-content: space-between; font-size: 12px; margin-bottom: 4px;">
            <span>{name}</span>
            <span style="color: {color};">{percent}% BURNOUT ({level})</span>
        </div>
        <div class="progress-bar-bg" role="progressbar" aria-label="{name} burnout"
             aria-valuemin="0" aria-valuemax="100" aria-valuenow="{percent}"
             aria-valuetext="{percent}% burnout, {level}">
            <div class="progress-bar-fill" style="width: {percent}%; background: {color};"></div>
        </div>
    </div>
    """


def create_reward_chart(history):
    if not history:
        # Return empty chart
        fig = go.Figure()
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=0, r=0, t=0, b=0),
            height=200,
        )
        return fig

    days = [h["day"] for h in history]
    rewards = [h["cumulative_reward"] for h in history]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=days,
            y=rewards,
            mode="lines+markers",
            line=dict(color="#00D9FF", width=2),
            marker=dict(color="#FFB84D", size=6),
            fill="tozeroy",
            fillcolor="rgba(0, 217, 255, 0.1)",
        )
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=20, b=20),
        xaxis=dict(showgrid=False, title=dict(text="DAY", font=dict(size=10))),
        yaxis=dict(
            showgrid=True,
            gridcolor="#2A3447",
            title=dict(text="CUMULATIVE REWARD", font=dict(size=10)),
        ),
        height=240,
    )
    return fig


# ============================================================================
# UI BUILDER
# ============================================================================


def create_custom_gradio_ui(web_manager=None) -> gr.Blocks:
    """
    Build the Mission Control Dashboard.

    ``web_manager`` is OpenEnv's WebInterfaceManager (the episode lives on its
    environment); without one the dashboard drives a LocalManager of its own.
    """
    if web_manager is None:
        web_manager = LocalManager()

    with gr.Blocks(title="◉ Mission Control") as demo:
        gr.HTML(f"<style>{CUSTOM_CSS}</style>")
        # State persistence
        obs_state = gr.State(None)
        history_state = gr.State([])

        # 1. HEADER
        with gr.HTML():
            gr.HTML("""
            <div class="mc-header">
                <div>
                    <h1 class="mc-title">◉ MISSION CONTROL</h1>
                </div>
                <div style="display: flex; gap: 30px; font-size: 11px;">
                    <div style="display: flex; align-items: center;">
                        <span class="status-dot" aria-hidden="true"></span>
                        <span style="letter-spacing: 1px;">SYSTEM: ACTIVE</span>
                    </div>
                </div>
            </div>
            """)

        with gr.Row():
            # 2. LEFT PANEL: SITUATION
            with gr.Column(scale=1, min_width=280):
                gr.HTML('<h2 class="panel-title"><span aria-hidden="true">📡</span> SITUATION</h2>')

                with gr.Row():
                    comp_box = gr.HTML(metric_card("COMPLETION", "0%"))
                    days_box = gr.HTML(metric_card("DAYS LEFT", "0", color="red"))

                with gr.Row():
                    block_box = gr.HTML(metric_card("BLOCKED", "0", color="amber"))
                    budget_box = gr.HTML(metric_card("BUDGET", "$0", color="green"))

                gr.HTML(
                    '<h2 class="panel-title" style="margin-top: 30px;"><span aria-hidden="true">👥</span> TEAM STATUS</h2>'
                )
                team_meters = gr.HTML(
                    '<div class="event-log">Awaiting personnel deployment...</div>'
                )

            # 3. CENTER PANEL: DECISIONS
            with gr.Column(scale=1, min_width=280):
                gr.HTML('<h2 class="panel-title"><span aria-hidden="true">🎮</span> COMMANDS</h2>')

                task_selector = gr.Dropdown(
                    choices=scenario_choices(),
                    value=DEFAULT_SCENARIO,
                    label="SCENARIO (TASK SELECTION)",
                    interactive=True,
                )
                seed_input = gr.Number(
                    value=0,
                    precision=0,
                    minimum=0,
                    label="SEED (generated scenarios only; fixed scenarios ignore it)",
                    interactive=True,
                    visible=False,
                )

                reset_btn = gr.Button(
                    "↻ RESET & INITIALIZE PROTOCOL",
                    variant="secondary",
                    elem_classes=["secondary-btn"],
                )

                gr.Markdown("---")

                # Structured Assignment Controls
                auto_assign_btn = gr.Button("⚡ AUTO ASSIGN TASKS", variant="secondary")
                assignment_df = gr.Dataframe(
                    headers=["Employee", "Skill", "Task Assignment"],
                    datatype=["str", "str", "str"],
                    row_count=5,
                    column_count=3,
                    interactive=True,
                    label="PERSONNEL ASSIGNMENTS (edit the Task Assignment column)",
                    wrap=True,
                )

                with gr.Row():
                    contingency_select = gr.Dropdown(
                        choices=[
                            "none",
                            "request_overtime",
                            "hire_contractor",
                            "defer_low_priority_work",
                            "request_emergency_funding",
                        ],
                        value="none",
                        label="CONTINGENCY PROTOCOL",
                        min_width=140,
                    )
                    reprio_select = gr.Dropdown(
                        choices=[],
                        multiselect=True,
                        label="PRIORITY ESCALATION",
                        min_width=140,
                    )

                rest_select = gr.Dropdown(
                    choices=[],
                    multiselect=True,
                    label="REST: EMPLOYEES TO GIVE TODAY OFF",
                    info="They keep their task, are still paid and recover more burnout.",
                )
                # The next three only appear in scenarios that enable the mechanic.
                mitigate_select = gr.Dropdown(
                    choices=[],
                    multiselect=True,
                    visible=False,
                    label="MITIGATE RISKS (costs budget, before the risk's day)",
                )
                release_check = gr.Checkbox(
                    value=False,
                    visible=False,
                    label="RELEASE THE CONTRACTOR TODAY (stops their daily cost)",
                )
                cut_select = gr.Dropdown(
                    choices=[],
                    multiselect=True,
                    visible=False,
                    label="CUT SCOPE: TASKS TO NEGOTIATE OUT (costs stakeholder satisfaction)",
                )

                step_btn = gr.Button(
                    "▶ EXECUTE DAY CYCLE", variant="primary", elem_classes=["primary-btn"]
                )

            # 4. RIGHT PANEL: telemetry
            with gr.Column(scale=1, min_width=280):
                gr.HTML('<h2 class="panel-title"><span aria-hidden="true">📈</span> TELEMETRY</h2>')
                reward_plot = gr.Plot(label="Cumulative Reward")

                with gr.Row():
                    step_rew_box = gr.HTML(metric_card("STEP REWARD", "0.00", size=18))
                    tot_rew_box = gr.HTML(
                        metric_card("TOTAL ACCUMULATED", "0.00", color="cyan", size=18)
                    )

                score_box = gr.HTML(score_html(None))

                gr.HTML(
                    '<h2 class="panel-title" style="margin-top: 30px;"><span aria-hidden="true">📜</span> LOGGING</h2>'
                )
                event_log_html = gr.HTML(
                    '<div class="event-log" style="height: 250px;">Waiting for telemetry...</div>'
                )

        # 5. TASK TIMELINE (Gantt chart of the days played so far)
        gr.HTML('<h2 class="panel-title">TASK TIMELINE</h2>')
        gantt_plot = gr.Plot(label="Task progress by day (Gantt chart)")

        # 6. DEPENDENCY GRAPH (critical path highlighted)
        with gr.Accordion("DEPENDENCY GRAPH (critical path highlighted)", open=False):
            dependency_plot = gr.Plot(
                label="Task dependencies; the critical path is the thick line"
            )

        # 7. REPLAY VIEWER for JSONL trajectories (evaluate.py / inference.py --trajectories)
        replay_state = gr.State(None)
        with gr.Accordion("REPLAY VIEWER (JSONL trajectories)", open=False):
            with gr.Row():
                replay_upload = gr.File(
                    label="UPLOAD A TRAJECTORY (.jsonl)", file_types=[".jsonl"], type="filepath"
                )
                replay_pick = gr.Dropdown(
                    choices=list_trajectory_files(),
                    value=None,
                    label="OR PICK A FILE FOUND ON THE SERVER",
                    interactive=True,
                )
            replay_summary_md = gr.Markdown("No trajectory loaded.")
            # maximum must exceed minimum (gradio >= 6 rejects equal bounds), so an
            # empty or one-frame replay keeps maximum=1 with the slider disabled.
            replay_slider = gr.Slider(
                minimum=0, maximum=1, step=1, value=0, label="STEP", interactive=False
            )
            replay_label = gr.Markdown("")
            replay_text = gr.Textbox(
                label="OBSERVATION (text rendering)", lines=18, max_lines=40, interactive=False
            )
            with gr.Row():
                replay_action = gr.JSON(label="ACTION TAKEN")
                replay_breakdown = gr.Dataframe(
                    headers=["Component", "Value"],
                    datatype=["str", "number"],
                    label="REWARD BREAKDOWN",
                    interactive=False,
                )

        # ========================================================================
        # LOGIC & WIRING
        # ========================================================================

        # Every panel update_ui_components fills, in its return order.
        ui_outputs = [
            comp_box,
            days_box,
            block_box,
            budget_box,
            team_meters,
            assignment_df,
            reprio_select,
            reward_plot,
            step_rew_box,
            tot_rew_box,
            event_log_html,
            gantt_plot,
            dependency_plot,
            rest_select,
            mitigate_select,
            release_check,
            cut_select,
            score_box,
        ]

        def update_ui_components(obs_dict, history):
            if not obs_dict:
                return [gr.update()] * len(ui_outputs)

            # Format Metrics
            comp_html = metric_card(
                "COMPLETION", f"{int(obs_dict.get('project_completion', 0) * 100)}%"
            )
            days_html = metric_card(
                "DAYS LEFT", f"{obs_dict.get('days_remaining', 0)}", color="red"
            )
            block_html = metric_card(
                "BLOCKED", f"{obs_dict.get('blocked_tasks', 0)}", color="amber"
            )
            budget_html = metric_card(
                "BUDGET", f"${int(obs_dict.get('budget_remaining', 0))}", color="green"
            )

            # Format Team
            team_html = '<div style="padding: 10px;">'
            employees = obs_dict.get("employees", [])
            for e in employees:
                team_html += format_burnout_html(e.get("id"), e.get("burnout", 0))
            team_html += "</div>"

            # Format Assignment Dataframe
            tasks = obs_dict.get("tasks", [])

            df_data = []
            for e in employees:
                df_data.append(
                    [
                        e.get("id"),
                        " • ".join(e.get("skills", [])),
                        e.get("assigned_task_id") or "None",
                    ]
                )

            # Format Log
            log_entries = ""
            for h in reversed(history):
                log_entries += f'<div class="log-entry"><span class="log-day">D{h["day"]}</span> {h["message"]}</div>'
            log_html = f'<div class="event-log" style="height: 250px;">{log_entries}</div>'

            # Rewards
            step_rew_html = metric_card("STEP REWARD", f"{obs_dict.get('reward', 0):.2f}", size=18)
            total_rew = history[-1]["cumulative_reward"] if history else 0
            tot_rew_html = metric_card(
                "TOTAL ACCUMULATED", f"{total_rew:.2f}", color="cyan", size=18
            )

            options = obs_dict.get("ui_options") or {}

            # Task & Reprio options
            todo_tasks = [t.get("id") for t in tasks if t.get("status") != "done"]

            return [
                comp_html,
                days_html,
                block_html,
                budget_html,
                team_html,
                pd.DataFrame(df_data, columns=["Employee", "Skill", "Task Assignment"]),
                gr.update(choices=todo_tasks),
                create_reward_chart(history),
                step_rew_html,
                tot_rew_html,
                log_html,
                gantt_figure(history, obs_dict.get("day", 0) + obs_dict.get("days_remaining", 0)),
                dependency_figure(obs_dict),
                gr.update(choices=[e.get("id") for e in employees]),
                gr.update(
                    choices=[
                        r.get("id")
                        for r in obs_dict.get("risks", [])
                        if not r.get("triggered") and not r.get("mitigated")
                    ],
                    value=[],
                    visible=bool(options.get("risk_mitigation")),
                ),
                gr.update(value=False, visible=bool(options.get("contractor_release"))),
                gr.update(
                    choices=cuttable_tasks(obs_dict),
                    value=[],
                    visible=bool(options.get("scope_negotiation")),
                ),
                score_html(obs_dict.get("ui_score")),
            ]

        def _normalize_observation(serialized: Dict[str, Any]) -> Dict[str, Any]:
            """Convert web_manager serialized payload into one observation dict for UI."""
            obs = dict(serialized.get("observation", {}) if isinstance(serialized, dict) else {})
            obs["reward"] = (
                serialized.get("reward", obs.get("reward", 0.0))
                if isinstance(serialized, dict)
                else obs.get("reward", 0.0)
            )
            obs["done"] = (
                serialized.get("done", obs.get("done", False))
                if isinstance(serialized, dict)
                else obs.get("done", False)
            )
            return obs

        async def reset_env(task_name, seed, history):
            serialized = await web_manager.reset_environment(reset_kwargs(task_name, seed))
            obs = _normalize_observation(serialized)
            obs["ui_options"] = scenario_options(task_name, seed)
            new_history = [
                {
                    "day": obs.get("day", 1),
                    "message": obs.get("message") or f"Mission reset for task '{task_name}'",
                    "cumulative_reward": 0.0,
                    "snapshot": snapshot(obs),
                }
            ]
            return obs, new_history

        def _parse_assignments(df_value) -> List[Dict[str, str]]:
            rows = []
            if isinstance(df_value, pd.DataFrame):
                rows = df_value.fillna("").to_dict("records")
            elif isinstance(df_value, dict):
                headers = df_value.get("headers", [])
                data = df_value.get("data", [])
                for row_vals in data:
                    row = {
                        headers[i]: row_vals[i] if i < len(row_vals) else ""
                        for i in range(len(headers))
                    }
                    rows.append(row)
            elif isinstance(df_value, list):
                for row_vals in df_value:
                    if isinstance(row_vals, (list, tuple)) and len(row_vals) >= 3:
                        rows.append(
                            {
                                "Employee": row_vals[0],
                                "Skill": row_vals[1],
                                "Task Assignment": row_vals[2],
                            }
                        )

            assignments = []
            for row in rows:
                employee_id = str(row.get("Employee", "")).strip()
                task_id = str(row.get("Task Assignment", "")).strip()
                if employee_id and task_id and task_id.lower() != "none":
                    assignments.append({"employee_id": employee_id, "task_id": task_id})
            return assignments

        async def execute_day_cycle(
            df_value,
            contingency,
            reprio,
            task_name,
            seed,
            obs_dict,
            history,
            rest=None,
            mitigate=None,
            release=False,
            cut=None,
        ):
            if not obs_dict:
                serialized = await web_manager.reset_environment(reset_kwargs(task_name, seed))
                obs_dict = _normalize_observation(serialized)
                obs_dict["ui_options"] = scenario_options(task_name, seed)

            options = obs_dict.get("ui_options") or {}
            action_data = build_action_data(
                _parse_assignments(df_value),
                contingency,
                reprio,
                rest,
                mitigate,
                release,
                cut,
                options,
            )

            serialized = await web_manager.step_environment(action_data)
            obs = _normalize_observation(serialized)
            obs["ui_options"] = options

            prev_history = list(history or [])
            cumulative_before = prev_history[-1]["cumulative_reward"] if prev_history else 0.0
            reward = float(obs.get("reward", 0.0) or 0.0)
            prev_history.append(
                {
                    "day": obs.get("day", 1),
                    "message": obs.get("message")
                    or f"Executed day cycle ({len(action_data['assignments'])} assignments)",
                    "cumulative_reward": cumulative_before + reward,
                    "snapshot": snapshot(obs),
                }
            )
            if obs.get("done"):
                try:
                    obs["ui_score"] = score_breakdown(
                        web_manager.env.get_project_state(),
                        obs,
                        prev_history[-1]["cumulative_reward"],
                    )
                except Exception:  # no project state to grade (should not happen after a step)
                    obs["ui_score"] = None
            return obs, prev_history

        def auto_assign_tasks(obs_dict):
            if not obs_dict:
                return pd.DataFrame(columns=["Employee", "Skill", "Task Assignment"])

            tasks = list(obs_dict.get("tasks", []))
            employees = list(obs_dict.get("employees", []))
            if not tasks or not employees:
                return pd.DataFrame(columns=["Employee", "Skill", "Task Assignment"])

            task_by_id = {t.get("id"): t for t in tasks}

            def is_ready(task):
                if task.get("status") in ["done", "cancelled", "deferred", "dropped", "blocked"]:
                    return False
                for dep in task.get("dependencies", []):
                    dep_task = task_by_id.get(dep)
                    if not dep_task or dep_task.get("status") != "done":
                        return False
                return True

            ready_tasks = [t for t in tasks if is_ready(t)]
            priority_rank = {"critical": 0, "high": 1, "medium": 2, "low": 3}
            ready_tasks.sort(
                key=lambda t: (
                    priority_rank.get(t.get("priority", "low"), 4),
                    not t.get("is_critical_path", False),
                    t.get("remaining_effort", 999),
                )
            )

            available_employees = [e for e in employees if e.get("available", True)]
            assignments = {}
            used_tasks = set()

            for emp in available_employees:
                best_task = None
                best_score: float = -10
                emp_skills = set(emp.get("skills", []))
                for task in ready_tasks:
                    task_id = task.get("id")
                    if not task_id or task_id in used_tasks:
                        continue
                    required = task.get("required_skill", "")
                    score: float = 0
                    if required in emp_skills:
                        score += 10
                    elif any(s in required for s in emp_skills):
                        score += 5
                    score += 2 if task.get("is_critical_path") else 0
                    score -= float(emp.get("burnout", 0.0)) * 3
                    if score > best_score:
                        best_score = score
                        best_task = task
                if best_task and best_score >= 0:
                    task_id = best_task.get("id")
                    assignments[emp.get("id")] = task_id
                    used_tasks.add(task_id)

            rows = []
            for emp in employees:
                rows.append(
                    [
                        emp.get("id", ""),
                        " • ".join(emp.get("skills", [])),
                        assignments.get(emp.get("id"), "None"),
                    ]
                )

            return pd.DataFrame(rows, columns=["Employee", "Skill", "Task Assignment"])

        def load_replay_file(upload, picked):
            """Load the uploaded (or picked) trajectory and point the slider at its frames."""
            path = upload or picked
            if not path:
                return None, gr.update(maximum=1, value=0, interactive=False), "No file chosen."
            try:
                replay = load_replay(path)
            except ReplayError as error:
                return None, gr.update(maximum=1, value=0, interactive=False), f"**Error:** {error}"
            last = len(replay["frames"]) - 1
            return (
                replay,
                gr.update(maximum=max(last, 1), value=0, interactive=last > 0),
                replay_summary(replay),
            )

        def show_replay_frame(replay, index):
            """The slider's frame: label, rendered observation, action and reward breakdown."""
            if not replay:
                return "", "", None, pd.DataFrame(columns=["Component", "Value"])
            frame = replay_frame(replay, index)
            reward = "" if frame["reward"] is None else f" | reward {frame['reward']:.3f}"
            note = ""
            if frame["info"] and frame["info"].get("fallback"):
                note = " | heuristic fallback (the LLM reply was unusable)"
            return (
                f"**{frame['label']}**{reward}{note}",
                frame["text"],
                frame["action"],
                pd.DataFrame(frame["breakdown"], columns=["Component", "Value"]),
            )

        def refresh_replay_files():
            return gr.update(choices=list_trajectory_files())

        def preview_scenario(task_name, seed):
            """Show a scenario's real first observation (a fresh reset) before any episode."""
            obs = default_observation(task_name, seed)
            obs["ui_options"] = scenario_options(task_name, seed)
            return update_ui_components(obs, [])

        def toggle_seed(task_name):
            return gr.update(visible=is_generated(task_name))

        # Note: In a real OpenEnv context, create_app attaches the environment instance.
        # These function signatures must match what OpenEnv expects if it binds directly.
        # However, we'll keep our updated logic for a premium experience.

        reset_btn.click(
            fn=reset_env,
            inputs=[task_selector, seed_input, history_state],
            outputs=[obs_state, history_state],
        ).then(
            fn=update_ui_components,
            inputs=[obs_state, history_state],
            outputs=ui_outputs,
        )

        auto_assign_btn.click(
            fn=auto_assign_tasks,
            inputs=[obs_state],
            outputs=[assignment_df],
        )

        step_btn.click(
            fn=execute_day_cycle,
            inputs=[
                assignment_df,
                contingency_select,
                reprio_select,
                task_selector,
                seed_input,
                obs_state,
                history_state,
                rest_select,
                mitigate_select,
                release_check,
                cut_select,
            ],
            outputs=[obs_state, history_state],
        ).then(
            fn=update_ui_components,
            inputs=[obs_state, history_state],
            outputs=ui_outputs,
        )

        task_selector.change(fn=toggle_seed, inputs=[task_selector], outputs=[seed_input]).then(
            fn=preview_scenario, inputs=[task_selector, seed_input], outputs=ui_outputs
        )
        seed_input.change(
            fn=preview_scenario, inputs=[task_selector, seed_input], outputs=ui_outputs
        )
        replay_outputs = [replay_label, replay_text, replay_action, replay_breakdown]
        for source in (replay_upload, replay_pick):
            source.change(
                fn=load_replay_file,
                inputs=[replay_upload, replay_pick],
                outputs=[replay_state, replay_slider, replay_summary_md],
            ).then(
                fn=show_replay_frame, inputs=[replay_state, replay_slider], outputs=replay_outputs
            )
        replay_slider.change(
            fn=show_replay_frame, inputs=[replay_state, replay_slider], outputs=replay_outputs
        )
        demo.load(fn=refresh_replay_files, outputs=[replay_pick])
        demo.load(fn=preview_scenario, inputs=[task_selector, seed_input], outputs=ui_outputs)

    return demo


# Export for OpenEnv
def build_gradio_ui(web_manager=None, *args, **kwargs) -> gr.Blocks:
    """Builder function compatible with OpenEnv's gradio_builder parameter."""
    return create_custom_gradio_ui(web_manager=web_manager)
