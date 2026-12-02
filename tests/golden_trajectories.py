"""
Golden trajectories: record and replay a fixed action script per scenario.

Each tests/golden/<scenario>.json holds a fixed action script (recorded once
from the heuristic policy in inference.py) and what the environment produced
for it: every step's reward, raw reward and reward breakdown, and a summary of
the final state including the final score. tests/test_golden.py replays the
script and fails on any difference, so a change to the simulation or scoring
can't slip in unannounced.

Regenerate with scripts/regen_golden.py (see its docstring) after an
intended change, and say so in the commit.
"""

import json
import math
from pathlib import Path
from typing import Any, Dict, List

from apm_env.graders import SCORING_VERSION
from apm_env.models import ProjectAction, ProjectObservation
from apm_env.server.environment import AdaptiveProjectManagerEnv

GOLDEN_DIR = Path(__file__).resolve().parent / "golden"
SCENARIOS = ("easy", "medium", "hard")

# Floats are compared with this relative tolerance: Python versions may sum
# floats differently in the last bits (3.12 changed sum()), which isn't a
# behaviour change.
REL_TOL = 1e-9
ABS_TOL = 1e-9


def golden_path(task_id: str) -> Path:
    return GOLDEN_DIR / f"{task_id}.json"


def record_heuristic_actions(task_id: str) -> List[Dict[str, Any]]:
    """Run the heuristic policy once and return the actions it took, as dicts."""
    from inference import get_heuristic_action

    env = AdaptiveProjectManagerEnv()
    obs = env.reset(task_id=task_id)
    actions = []
    while not obs.done:
        action = get_heuristic_action(
            tasks=obs.tasks,
            employees=obs.employees,
            day=obs.day,
            days_remaining=obs.days_remaining,
            average_burnout=obs.average_burnout,
        )
        actions.append(action.model_dump(exclude={"metadata"}))
        obs = env.step(action)
    return actions


def _step_summary(obs: ProjectObservation) -> Dict[str, Any]:
    return {
        "day": obs.day,
        "reward": obs.reward,
        "raw_reward": obs.raw_reward,
        "reward_breakdown": dict(obs.reward_breakdown),
        "done": obs.done,
    }


def _final_summary(env: AdaptiveProjectManagerEnv, obs: ProjectObservation) -> Dict[str, Any]:
    ps = env.get_project_state()
    return {
        "final_score": obs.final_score,
        "day": ps.day,
        "budget_total": ps.budget_total,
        "budget_spent": ps.budget_spent,
        "stakeholder_satisfaction": ps.stakeholder_satisfaction,
        "project_completion": obs.project_completion,
        "average_burnout": obs.average_burnout,
        "completed_tasks": list(ps.completed_tasks),
        "overtime_active": ps.overtime_active,
        "contractor_hired": ps.contractor_hired,
        "low_priority_deferred": ps.low_priority_deferred,
        "emergency_funding_used": ps.emergency_funding_used,
        "reprioritizations_used": ps.reprioritizations_used,
        "tasks": {
            t.id: {
                "status": t.status,
                "priority": t.priority,
                "remaining_effort": t.remaining_effort,
            }
            for t in ps.tasks
        },
        "employees": {
            e.id: {"available": e.available, "burnout": e.burnout, "workload": e.workload}
            for e in ps.employees
        },
    }


def play(task_id: str, actions: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Replay an action script and return the golden record for it.

    The episode runs until it ends; if the script runs out first, the
    remaining days get no-op actions. Script entries left over after the
    episode ends are ignored (and kept in the record).
    """
    env = AdaptiveProjectManagerEnv()
    obs = env.reset(task_id=task_id)
    steps = []
    queue = list(actions)
    while not obs.done:
        action = ProjectAction(**queue.pop(0)) if queue else ProjectAction()
        obs = env.step(action)
        steps.append(_step_summary(obs))
    return {
        "scenario": task_id,
        "scoring_version": SCORING_VERSION,
        "actions": actions,
        "steps": steps,
        "final": _final_summary(env, obs),
    }


def load(task_id: str) -> Dict[str, Any]:
    return json.loads(golden_path(task_id).read_text(encoding="utf-8"))


def dump(record: Dict[str, Any]) -> str:
    return json.dumps(record, indent=2) + "\n"


def differences(expected: Any, actual: Any, path: str = "") -> List[str]:
    """List where two golden records differ (floats compared with a tolerance)."""
    if isinstance(expected, bool) or isinstance(actual, bool):
        return [] if expected == actual else [f"{path}: {expected!r} != {actual!r}"]
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        if math.isclose(expected, actual, rel_tol=REL_TOL, abs_tol=ABS_TOL):
            return []
        return [f"{path}: {expected!r} != {actual!r}"]
    if isinstance(expected, dict) and isinstance(actual, dict):
        diffs = []
        for key in sorted(set(expected) | set(actual), key=str):
            sub = f"{path}.{key}" if path else str(key)
            if key not in actual:
                diffs.append(f"{sub}: missing")
            elif key not in expected:
                diffs.append(f"{sub}: unexpected")
            else:
                diffs.extend(differences(expected[key], actual[key], sub))
        return diffs
    if isinstance(expected, list) and isinstance(actual, list):
        diffs = []
        if len(expected) != len(actual):
            diffs.append(f"{path}: length {len(expected)} != {len(actual)}")
        for i, (e, a) in enumerate(zip(expected, actual)):
            diffs.extend(differences(e, a, f"{path}[{i}]"))
        return diffs
    return [] if expected == actual else [f"{path}: {expected!r} != {actual!r}"]
