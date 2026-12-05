# Write your first policy

The tutorial is a notebook, [`examples/first_policy.ipynb`](https://github.com/VirusHacks/AdaptiveProjectManagerEnv/blob/main/examples/first_policy.ipynb)
(GitHub renders it). In about forty lines it:

1. starts a scenario and prints the observation (tasks, people, budget);
2. implements a `Policy` subclass: `act(observation)` returns a
   `ProjectAction` whose `assignments` give each idle, rested employee the most
   important ready task they have the skill for;
3. plays it with `run_episode` and compares its score with the built-in idle and
   heuristic policies on `easy`, `medium` and `hard`;
4. lists what to try next (rest, escalation, contingency actions, generated
   scenarios, RL training).

Run it from a checkout:

```bash
uv sync --extra dev
uv run --with jupyter jupyter lab examples/first_policy.ipynb
```

The field tables you need are in the [API reference](API.md); the reasoning
behind the actions is in [State and actions](State_Actions.md). A test
(`tests/test_first_policy_notebook.py`) runs every code cell of the notebook, so
the tutorial stays in step with the code.
