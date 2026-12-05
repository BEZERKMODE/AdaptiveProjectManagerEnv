# Trajectory files (JSONL)

`scripts/evaluate.py --trajectories DIR` and `inference.py --trajectories DIR`
write one file per episode, one JSON object per line, in the order below
(`apm_env/trajectories.py`; `read_trajectory(path)` loads a file). Schema
version 1.

| Record | Fields |
| --- | --- |
| `start` (first line) | `schema_version` (1), `task_id`, `policy` (e.g. `heuristic`, `random`, `llm:<model>`), `seed` (the policy's seed, or `null`), `scoring_version`, `observation` (the reset observation) |
| `step` (one per day) | `step` (1, 2, ...), `observation` (the one the action was chosen from), `action`, `reward` (scaled, what the agent receives; the final step's includes the terminal reward), `raw_reward`, `reward_breakdown` (component -> raw value; sums to `raw_reward`), `done`, optional `info` |
| `end` (last line) | `steps`, `episode_return` (sum of `reward`, terminal reward included), `final_score` (the grader's score), `observation` (the final one) |

Every record also has `type`: `start`, `step` or `end`.

- `action` is a `ProjectAction` without `metadata`:
  `{"assignments": [{"employee_id": ..., "task_id": ...}], "reprioritized_tasks": [...], "contingency_action": ...}`.
  `ProjectAction.model_validate(record["action"])` reads it back.
- `observation` is a compact `ProjectObservation`: `metadata` and the fields
  stored on the record itself (`reward`, `raw_reward`, `reward_breakdown`,
  `done`, `final_score`, `scoring_version`) are left out; everything else is
  kept. `ProjectObservation.model_validate(record["observation"])` reads it
  back.
- `info` (inference.py only): `{"fallback": true}` when the heuristic chose
  the day's action because the LLM call failed or its reply was unusable.
- A file without an `end` record is an episode that failed. An `inference.py`
  episode cut short by `--max-steps` ends normally, with `done: false` on its
  last step and the grader's score of the last state.

File names: `<policy>_<scenario>[_<seed>].jsonl` from `evaluate.py`,
`llm_<model>_<scenario>.jsonl` from `inference.py` (characters other than
letters, digits, `-`, `.` and `_` become `-`).
