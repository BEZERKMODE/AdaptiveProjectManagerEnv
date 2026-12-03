"""
Inference Script for Adaptive Project Manager Environment
=========================================================

Runs an LLM agent (any OpenAI-compatible endpoint) on the easy, medium and
hard scenarios and prints a structured log of every episode.

Configuration (environment variables or a local .env file):
    API_BASE_URL   The API endpoint for the LLM.
    MODEL_NAME     The model identifier to use for inference.
    HF_TOKEN       Your Hugging Face / API key.

Command-line options:
    --no-fallback  Fail the episode when the LLM call fails or its reply can't
                   be parsed, instead of playing that day with the heuristic
                   policy.
    --keep-going   When an episode fails, score it 0 and go on with the next
                   task, exiting with status 0. Without it the script stops at
                   the first failed episode and exits with status 1.

STDOUT FORMAT:
    [START] task=<task_name>
    [STEP] day=<n> action={...} reward=<0.00>
    [STATS] task=<task_name> steps=<n> llm_actions=<n> fallbacks=<n> api_errors=<n> parse_errors=<n>
    [END] task=<task_name> score=<score>
    [SUMMARY] average_score=<score> errors=<n>

A failed episode prints [ERROR] task=<task_name> <exception> before its
[STATS] and [END] lines (score 0).

A fallback is a day the heuristic policy played because the LLM call raised
(api_errors) or its reply was not a valid action (parse_errors). A score with
fallbacks > 0 is partly the heuristic's, not the model's.
"""

import argparse
import asyncio
import inspect
import json
import os
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from openai import OpenAI

from apm_env.client import AdaptiveProjectManagerClient
from apm_env.graders import GRADER_REGISTRY
from apm_env.models import Assignment, EmployeeState, ProjectAction, TaskState
from apm_env.names import DEFAULT_IMAGE


def load_local_env_file(path: str = ".env") -> None:
    env_path = Path(__file__).resolve().parent / path
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


load_local_env_file()

IMAGE_NAME = os.getenv("LOCAL_IMAGE_NAME") or os.getenv("IMAGE_NAME") or DEFAULT_IMAGE
API_KEY = os.getenv("HF_TOKEN") or os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY")

API_BASE_URL = os.getenv("API_BASE_URL") or "https://router.huggingface.co/v1"
MODEL_NAME = os.getenv("MODEL_NAME") or "Qwen/Qwen2.5-72B-Instruct"

TASKS = ["easy", "medium", "hard"]
MAX_STEPS = 50  # Maximum steps per task
TEMPERATURE = 0.3
MAX_TOKENS = 500

SYSTEM_PROMPT = textwrap.dedent("""
    You are a project manager AI for a software development project.
    Your goal is to maximize the final project score by completing tasks before the deadline
    while managing budget, team health, and stakeholder satisfaction.

    You must respond with a valid JSON action with this structure:
    {
        "assignments": [{"employee_id": "emp_X", "task_id": "task_Y"}, ...],
        "reprioritized_tasks": [],
        "contingency_action": "none"
    }

    STRATEGY GUIDELINES:
    1. DEPENDENCY CHAINS: Always check task dependencies. Prioritize tasks that unblock
       the most downstream work. Completing a blocker is worth more than completing a leaf task.
       NOTE: Some tasks are "Mutually Exclusive" (e.g., Buy vs Build). Completing one
       automatically cancels the other and unblocks the shared downstream dependencies.
    2. SKILL MATCHING: Assign employees whose skills match the task's required_skill.
       Exact match = 1.0 productivity, partial = 0.5, mismatch = 0.0.
    3. THE MYTHICAL MAN-MONTH: Assigning 2+ employees to the same task causes coordination
       tax (Productivity drops to 80% with 2 devs, 60% with 3+ devs).
    4. PAIR PROGRAMMING IMMUNITY: Assigning 2+ employees to a task grants complete
       immunity against Technical Debt bug spawning. Use this for high-risk critical tasks.
    5. CRITICAL PATH: Tasks marked is_critical_path=true determine the deadline.
    6. BURNOUT MANAGEMENT: Employees with burnout > 0.8 work at 50% capacity.
       Rotate employees or leave some idle to recover. Burnout above 0.6 triggers penalties.
    7. CONTINGENCY TIMING:
       - "request_overtime": Increase short-term speed; increases long-term burnout.
       - "hire_contractor": Add capacity; reduces budget.
       - "defer_low_priority_work": Drop non-critical scope to focus on blockers.
       - "request_emergency_funding": Grants +$20k instantly (once per project); slashes stakeholder satisfaction.
       - "none": Default.
    8. LONG-TERM THINKING: Overtime today causes burnout tomorrow. Rushed work results in
       Technical Debt (bugs appearing in backlog 2-4 days later).
    9. Don't assign unavailable employees. Don't assign to blocked, done, cancelled or
       deferred tasks.

    Reply ONLY with the JSON action, no other text.
""").strip()


def log_start(task: str) -> None:
    print(f"[START] task={task}", flush=True)


def log_step(day: int, action: Dict, reward: float) -> None:
    action_str = json.dumps(action, separators=(",", ":"))
    print(f"[STEP] day={day} action={action_str} reward={reward:.2f}", flush=True)


def log_end(task: str, score: float) -> None:
    print(f"[END] task={task} score={score:.2f}", flush=True)


@dataclass
class EpisodeStats:
    """Where each day's action came from in one episode."""

    steps: int = 0
    llm_actions: int = 0
    api_errors: int = 0
    parse_errors: int = 0

    @property
    def fallbacks(self) -> int:
        """Days the heuristic policy played instead of the LLM."""
        return self.api_errors + self.parse_errors


def log_stats(task: str, stats: EpisodeStats) -> None:
    print(
        f"[STATS] task={task} steps={stats.steps} llm_actions={stats.llm_actions} "
        f"fallbacks={stats.fallbacks} api_errors={stats.api_errors} "
        f"parse_errors={stats.parse_errors}",
        flush=True,
    )


class LLMActionError(RuntimeError):
    """The LLM gave no usable action and falling back to the heuristic is disabled."""


@dataclass
class EpisodeResult:
    """The outcome of one episode; error is set (and score 0) when it failed."""

    task_id: str
    score: float
    stats: EpisodeStats
    error: Optional[str] = None


class UngradableEpisodeError(RuntimeError):
    """The episode hit the step limit and its final state can't be fetched to grade it."""


async def grade_unfinished_episode(env, task_id: str) -> float:
    """
    Score an episode stopped by the step limit with the scenario's real grader.

    The grader needs the full ProjectState (budget spent, stakeholder
    satisfaction, ...), which observations don't carry. An in-process
    environment exposes it through get_project_state(); the Docker/HTTP client
    can't fetch it (the server's /state holds only the episode id and step
    count), so there the episode can't be scored and UngradableEpisodeError is
    raised. Every scenario ends by its own deadline (at most 22 days today),
    well inside the default step limit.
    """
    get_project_state = getattr(env, "get_project_state", None)
    if get_project_state is None:
        raise UngradableEpisodeError(
            f"task {task_id} did not finish within the step limit, and this environment "
            "client can't fetch the final project state to grade it; raise the step limit"
        )
    state = get_project_state()
    if inspect.isawaitable(state):
        state = await state
    # The environment picks the grader the same way (engine/observation.py).
    grader = GRADER_REGISTRY.get(state.task_id, GRADER_REGISTRY["easy"])
    return grader(state)


def build_user_prompt(
    day: int,
    days_remaining: int,
    budget_remaining: float,
    project_completion: float,
    average_burnout: float,
    tasks: List[TaskState],
    employees: List[EmployeeState],
    message: str,
) -> str:
    """Build the user prompt with current state."""

    # Format tasks
    task_lines = []
    for t in tasks:
        status_char = {
            "todo": "[ ]",
            "in_progress": "[~]",
            "blocked": "[B]",
            "done": "[X]",
            "cancelled": "[C]",
            "deferred": "[D]",
        }.get(t.status, "[?]")
        deps = f" (depends on: {', '.join(t.dependencies)})" if t.dependencies else ""
        assigned = f" [assigned: {', '.join(t.assigned_employees)}]" if t.assigned_employees else ""
        mx = f" [exclusive_with: {t.mutually_exclusive_with}]" if t.mutually_exclusive_with else ""
        cost = f" [fixed_cost: ${t.fixed_cost:,.0f}]" if t.fixed_cost > 0 else ""
        task_lines.append(
            f"  {status_char} {t.id}: {t.name} | priority={t.priority} | skill={t.required_skill} | "
            f"effort_rem={t.remaining_effort:.1f} | critical={t.is_critical_path}{mx}{cost}{deps}{assigned}"
        )

    # Format employees
    emp_lines = []
    for e in employees:
        avail = "AVAILABLE" if e.available else "UNAVAILABLE"
        assigned = f" -> {e.assigned_task_id}" if e.assigned_task_id else " -> unassigned"
        emp_lines.append(
            f"  {avail} {e.id} ({e.name}): skills={e.skills} | burnout={e.burnout:.2f} | workload={e.workload:.1f}{assigned}"
        )

    return textwrap.dedent(f"""
        === Day {day} / {day + days_remaining} ===
        Days remaining: {days_remaining}
        Budget remaining: ${budget_remaining:,.0f}
        Project completion: {project_completion * 100:.1f}%
        Average team burnout: {average_burnout:.2f}

        Recent events: {message}

        TASKS:
        {chr(10).join(task_lines)}

        EMPLOYEES:
        {chr(10).join(emp_lines)}

        Decide your action for today. Reply with JSON only.
    """).strip()


def parse_action_response(response: str) -> Optional[ProjectAction]:
    """Parse LLM response into a ProjectAction."""
    try:
        # Clean up response - find JSON object
        response = response.strip()

        # Try to find JSON in the response
        start_idx = response.find("{")
        end_idx = response.rfind("}")

        if start_idx == -1 or end_idx == -1:
            return None

        json_str = response[start_idx : end_idx + 1]
        data = json.loads(json_str)

        assignments = [
            Assignment(employee_id=a["employee_id"], task_id=a["task_id"])
            for a in data.get("assignments", [])
        ]

        return ProjectAction(
            assignments=assignments,
            reprioritized_tasks=data.get("reprioritized_tasks", []),
            contingency_action=data.get("contingency_action", "none"),
        )
    # ValueError covers json.JSONDecodeError and pydantic's ValidationError
    # (e.g. an unknown contingency_action).
    except (ValueError, KeyError, TypeError, AttributeError):
        return None


def get_heuristic_action(
    tasks: List[TaskState],
    employees: List[EmployeeState],
    day: int,
    days_remaining: int,
    average_burnout: float,
) -> ProjectAction:
    """
    Fallback heuristic policy.

    Strategy:
    - Prioritize tasks that unblock the most downstream work
    - Assign best skill-matching available employee
    - Also reassign idle employees sitting on tasks that have other workers
    - Use contingency actions strategically based on schedule gap
    """
    assignments = []
    assigned_emp_ids = set()

    # Build a map of how many downstream tasks each task unblocks
    task_map = {t.id: t for t in tasks}
    downstream_count = {}
    for t in tasks:
        count = 0
        for other in tasks:
            if t.id in other.dependencies and other.status != "done":
                count += 1
        downstream_count[t.id] = count

    # Sort tasks: critical path first, then by downstream unlock value, then priority
    priority_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}

    # Filter to workable tasks (not finished, cancelled, deferred or blocked)
    available_tasks = []
    for t in tasks:
        if t.status in ["done", "cancelled", "deferred", "blocked"]:
            continue
        # Check if dependencies are met
        deps_met = all(
            task_map.get(dep_id) and task_map[dep_id].status == "done" for dep_id in t.dependencies
        )
        if deps_met or t.status == "in_progress":
            available_tasks.append(t)

    available_tasks.sort(
        key=lambda t: (
            priority_order.get(t.priority, 4),
            not t.is_critical_path,
            -downstream_count.get(t.id, 0),  # More downstream = higher priority
            t.remaining_effort,
        )
    )

    # Get available employees: unassigned first, then those on lower-priority work
    unassigned_employees = [e for e in employees if e.available and e.assigned_task_id is None]

    # Also consider employees currently on low-priority tasks that could be reassigned
    # to higher-priority work (only if their current task has other workers or is low priority)
    reassignable_employees = []
    for e in employees:
        if not e.available or e.assigned_task_id is None:
            continue
        current_task = task_map.get(e.assigned_task_id)
        if (
            current_task
            and current_task.priority in ["low", "medium"]
            and current_task.status == "in_progress"
        ):
            # Only reassign if there's higher-priority work needing their skill
            has_better_work = any(
                t.required_skill in e.skills
                and priority_order.get(t.priority, 4) < priority_order.get(current_task.priority, 4)
                for t in available_tasks
                if t.id != e.assigned_task_id
            )
            if has_better_work:
                reassignable_employees.append(e)

    all_available = unassigned_employees + reassignable_employees

    # Assign employees to tasks
    for task in available_tasks:
        if not all_available:
            break

        # Find best matching employee
        best_emp = None
        best_score: float = -1

        for emp in all_available:
            if emp.id in assigned_emp_ids:
                continue
            score: float = 0
            if task.required_skill in emp.skills:
                score = 10  # Exact skill match
            elif any(s in task.required_skill for s in emp.skills):
                score = 5  # Partial match

            # Prefer less burned out employees
            score -= emp.burnout * 5

            # Bonus for unblocking downstream tasks
            score += downstream_count.get(task.id, 0) * 2

            if score > best_score:
                best_score = score
                best_emp = emp

        if best_emp and best_score >= 0:
            assignments.append(Assignment(employee_id=best_emp.id, task_id=task.id))
            assigned_emp_ids.add(best_emp.id)

    # Determine contingency action
    contingency = "none"

    # Calculate schedule gap
    critical_tasks = [t for t in tasks if t.is_critical_path]
    critical_done = sum(1 for t in critical_tasks if t.status == "done")
    critical_total = len(critical_tasks)

    expected_progress = day / (day + days_remaining) if days_remaining > 0 else 1.0
    actual_progress = critical_done / critical_total if critical_total > 0 else 1.0

    if actual_progress < expected_progress - 0.2:
        # Behind schedule
        if average_burnout < 0.4:  # Stricter threshold than before
            contingency = "request_overtime"
        elif len(employees) < 5:
            contingency = "hire_contractor"
        else:
            contingency = "defer_low_priority_work"

    return ProjectAction(
        assignments=assignments,
        reprioritized_tasks=[],
        contingency_action=contingency,
    )


def get_model_action(
    client: OpenAI,
    day: int,
    days_remaining: int,
    budget_remaining: float,
    project_completion: float,
    average_burnout: float,
    tasks: List[TaskState],
    employees: List[EmployeeState],
    message: str,
    stats: Optional[EpisodeStats] = None,
    allow_fallback: bool = True,
) -> ProjectAction:
    """
    Get the day's action from the LLM.

    When the call raises or the reply is not a valid action, fall back to the
    heuristic policy and count it in ``stats`` (api_errors or parse_errors);
    with ``allow_fallback=False`` raise LLMActionError instead.
    """
    if stats is None:
        stats = EpisodeStats()

    user_prompt = build_user_prompt(
        day=day,
        days_remaining=days_remaining,
        budget_remaining=budget_remaining,
        project_completion=project_completion,
        average_burnout=average_burnout,
        tasks=tasks,
        employees=employees,
        message=message,
    )

    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            stream=False,
        )
        response = (completion.choices[0].message.content or "").strip()
    except Exception as exc:
        stats.api_errors += 1
        if not allow_fallback:
            raise LLMActionError(f"day {day}: LLM call failed: {exc!r}") from exc
    else:
        action = parse_action_response(response)
        if action is not None:
            stats.llm_actions += 1
            return action
        stats.parse_errors += 1
        if not allow_fallback:
            raise LLMActionError(f"day {day}: LLM reply is not a valid action: {response[:200]!r}")

    return get_heuristic_action(
        tasks=tasks,
        employees=employees,
        day=day,
        days_remaining=days_remaining,
        average_burnout=average_burnout,
    )


async def run_task(
    client: OpenAI,
    env,
    task_id: str,
    allow_fallback: bool = True,
    max_steps: int = MAX_STEPS,
) -> EpisodeResult:
    """
    Run a single task and return its result.

    Errors are caught, printed as an [ERROR] line and returned in
    EpisodeResult.error with a score of 0. An episode still running after max_steps is scored by the scenario's
    grader on its last state (see grade_unfinished_episode).
    """

    log_start(task=task_id)

    final_score = 0.0
    stats = EpisodeStats()
    error: Optional[str] = None

    try:
        result = await env.reset(task_id=task_id)
        obs = result.observation

        for step in range(1, max_steps + 1):
            if result.done:
                break

            # Get action from LLM or heuristic
            action = get_model_action(
                client=client,
                day=obs.day,
                days_remaining=obs.days_remaining,
                budget_remaining=obs.budget_remaining,
                project_completion=obs.project_completion,
                average_burnout=obs.average_burnout,
                tasks=obs.tasks,
                employees=obs.employees,
                message=obs.message,
                stats=stats,
                allow_fallback=allow_fallback,
            )

            # Execute action
            result = await env.step(action)
            stats.steps += 1
            obs = result.observation
            reward = result.reward or 0.0

            # Log step
            action_dict = {
                "assignments": [{"e": a.employee_id, "t": a.task_id} for a in action.assignments],
                "contingency": action.contingency_action,
            }
            log_step(day=obs.day, action=action_dict, reward=reward)

            if result.done:
                # Get final score - try direct field first, then metadata fallback
                final_score = (
                    obs.final_score
                    if obs.final_score is not None
                    else obs.metadata.get("final_score", 0.0)
                )
                break

        if not result.done:
            final_score = await grade_unfinished_episode(env, task_id)
            print(
                f"[WARN] task={task_id} stopped after {max_steps} steps without finishing; "
                f"scored the day-{obs.day} state with the {task_id} grader",
                flush=True,
            )

    except Exception as e:
        error = f"{type(e).__name__}: {e}"
        print(f"[ERROR] task={task_id} {error}", flush=True)
        final_score = 0.0

    # Generate CEO Post-Mortem Email
    if "obs" in locals() and obs is not None:
        burnout = obs.average_burnout
        budget = obs.budget_remaining
        completion = obs.project_completion

        email_body = ""
        if completion >= 0.99 and burnout < 0.5 and budget > 0:
            email_body = "Brilliant work. You delivered the project, kept the team sane, and stayed under budget. I'm promoting you."
        elif completion >= 0.99 and burnout >= 0.8:
            email_body = "The product shipped, but half the engineering team just quit because of 90% burnout. We cannot sustain this management style."
        elif completion < 0.5:
            email_body = (
                "Utter failure. You barely finished half the project. We are losing the client."
            )
        elif budget < 0:
            email_body = (
                "You delivered it, but you completely blew past the budget. Finance is furious."
            )
        else:
            email_body = "The project finished with acceptable margins, but there's room for improvement in your resource allocation."

        print("\n=== NEW MESSAGE FROM CEO ===")
        print(email_body)
        print("==============================\n", flush=True)

    log_stats(task=task_id, stats=stats)
    log_end(task=task_id, score=final_score)
    return EpisodeResult(task_id=task_id, score=final_score, stats=stats, error=error)


async def run_tasks(
    client: OpenAI,
    env,
    tasks: List[str],
    allow_fallback: bool = True,
    keep_going: bool = False,
    max_steps: int = MAX_STEPS,
) -> int:
    """
    Run each task in turn, print a [SUMMARY] line and return the exit status.

    A failed episode stops the run with status 1, unless keep_going: then it
    counts as a score of 0 and the run goes on (status 0).
    """
    results: List[EpisodeResult] = []
    for task_id in tasks:
        result = await run_task(
            client, env, task_id, allow_fallback=allow_fallback, max_steps=max_steps
        )
        results.append(result)
        if result.error is not None and not keep_going:
            break

    errors = sum(1 for r in results if r.error is not None)
    avg_score = sum(r.score for r in results) / len(results) if results else 0.0
    print(f"[SUMMARY] average_score={avg_score:.2f} errors={errors}", flush=True)
    if errors and not keep_going:
        failed = next(r for r in results if r.error is not None)
        print(
            f"error: task {failed.task_id} failed ({failed.error}); "
            "pass --keep-going to score failed episodes 0 and continue",
            file=sys.stderr,
        )
        return 1
    return 0


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--no-fallback",
        action="store_true",
        help="Fail the episode instead of playing the heuristic when the LLM gives no usable action",
    )
    parser.add_argument(
        "--keep-going",
        action="store_true",
        help="Score a failed episode 0 and continue with the next task (exit status 0)",
    )
    return parser.parse_args(argv)


async def main(argv: Optional[List[str]] = None) -> int:
    """Main inference loop over all tasks; returns the exit status."""

    args = parse_args(argv)
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

    env = await AdaptiveProjectManagerClient.from_docker_image(IMAGE_NAME)

    try:
        return await run_tasks(
            client,
            env,
            TASKS,
            allow_fallback=not args.no_fallback,
            keep_going=args.keep_going,
        )
    finally:
        try:
            await env.close()
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1:])))
