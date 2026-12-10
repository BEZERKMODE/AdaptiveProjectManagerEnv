# Adaptive Project Manager Environment

An [OpenEnv](https://github.com/meta-pytorch/OpenEnv) environment in which an
agent manages a software project day by day: it assigns people to tasks,
balances workload against burnout, handles scheduled events and risks, and is
graded on delivery, budget, quality and team health.

This site holds the design documents and results. The README in the
[repository](https://github.com/VirusHacks/AdaptiveProjectManagerEnv) has the
quick start, the full list of mechanics and the HTTP API.

| Page | Contents |
| --- | --- |
| [Write your first policy](first_policy.md) | A notebook that builds a small policy and scores it against the baselines |
| [Extending](EXTENDING.md) | Step-by-step recipes for adding policies, scenarios, RL algorithms, and optional mechanics |
| [Problem](Problem.md) | Why project management is a sequential decision problem and why fixed rules fail |
| [Architecture](Architecture.md) | System design, runtime flow, determinism guarantees |
| [Tasks](Tasks.md) | Scenario specifications, teams, dependencies, scheduled events |
| [State and actions](State_Actions.md) | Observation and action space design |
| [Reward design](Reward_Design.md) | Reward derivation, weights, anti-exploit defenses |
| [API reference](API.md) | Generated field tables for the action, observation and state models, the HTTP endpoints and the `Policy` interface |
| [Leaderboard](LEADERBOARD.md) | Benchmarked models and built-in policies |
| [Results](RESULTS.md) | The historical test report and the current section |
| [Trajectory format](TRAJECTORIES.md) | The JSONL episode log schema |
| [Accessibility](ACCESSIBILITY.md) | What the dashboard checks and what needs a manual look |

Also in the repository: [README](https://github.com/VirusHacks/AdaptiveProjectManagerEnv/blob/main/README.md),
[CHANGELOG](https://github.com/VirusHacks/AdaptiveProjectManagerEnv/blob/main/CHANGELOG.md) and
[CONTRIBUTING](https://github.com/VirusHacks/AdaptiveProjectManagerEnv/blob/main/CONTRIBUTING.md).
