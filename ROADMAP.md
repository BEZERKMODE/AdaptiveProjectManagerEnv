# Roadmap

Where AdaptiveProjectManagerEnv is heading, and where community contributions are most welcome.
Every item links to its tracking issue—comment `/take` on an open, unassigned issue to claim it
so work isn't duplicated.

If you are **new to reinforcement learning or open source**, start with section 1 below or browse
all [`good first issue`](https://github.com/VirusHacks/AdaptiveProjectManagerEnv/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
tickets.

## 1. Start here: RL beginners & good first issues

Self-contained tasks designed so anyone interested in RL can learn the environment and land a
clean first pull request without needing a GPU:

- **Write a `critical_path` baseline policy** in `apm_env/policies/` ([#316](https://github.com/VirusHacks/AdaptiveProjectManagerEnv/issues/316)) — learn the `Policy` interface, observations, actions, and `scripts/evaluate.py`.
- **10-minute Gymnasium RL quickstart guide** (`docs/RL_Quickstart.md`) ([#317](https://github.com/VirusHacks/AdaptiveProjectManagerEnv/issues/317)).
- **Plot `train_ppo.py` learning curves** against the heuristic and random baselines ([#318](https://github.com/VirusHacks/AdaptiveProjectManagerEnv/issues/318)).
- **Zero-install Google Colab notebook** for training MaskablePPO ([#319](https://github.com/VirusHacks/AdaptiveProjectManagerEnv/issues/319)).
- **Fix `examples/grpo_train.py` `make_config` on CPU / macOS** (`bf16` error) ([#320](https://github.com/VirusHacks/AdaptiveProjectManagerEnv/issues/320)).
- **Add `--show-rewards` and cleaner scenario help** to `scripts/play.py` ([#321](https://github.com/VirusHacks/AdaptiveProjectManagerEnv/issues/321)).
- **Support scenario group shorthands** (`shipped`, `generated`, `all`) in `scripts/evaluate.py` ([#322](https://github.com/VirusHacks/AdaptiveProjectManagerEnv/issues/322)).
- **Extending guide & Glossary** (`docs/EXTENDING.md` [#323](https://github.com/VirusHacks/AdaptiveProjectManagerEnv/issues/323), `docs/GLOSSARY.md` [#324](https://github.com/VirusHacks/AdaptiveProjectManagerEnv/issues/324)).
- **Targeted tests & CI coverage** for `loader.py` / `client.py` ([#325](https://github.com/VirusHacks/AdaptiveProjectManagerEnv/issues/325)), CLI scripts ([#326](https://github.com/VirusHacks/AdaptiveProjectManagerEnv/issues/326)), and Python 3.14 + Windows CI ([#327](https://github.com/VirusHacks/AdaptiveProjectManagerEnv/issues/327)).

## 2. RL training & leaderboard baselines (highest priority)

The benchmark currently has scripted baselines (`heuristic`, `idle`, `random`) on
[`docs/LEADERBOARD.md`](docs/LEADERBOARD.md), leaving wide headroom for learned policies and LLM
agents under `SCORING_VERSION` 2:

- **Full MaskablePPO baseline across the curriculum** (`easy` → `expert` and held-out test seeds) ([#328](https://github.com/VirusHacks/AdaptiveProjectManagerEnv/issues/328)).
- **Second RL algorithm baseline** (e.g. RecurrentPPO / PPO-LSTM, especially under `partial_observability`) ([#329](https://github.com/VirusHacks/AdaptiveProjectManagerEnv/issues/329)).
- **First `SCORING_VERSION` 2 LLM rows on the leaderboard** via `scripts/benchmark.py` ([#330](https://github.com/VirusHacks/AdaptiveProjectManagerEnv/issues/330)).
- **Prompt-feature ablation study** (`dependency_graph`, `critical_path`, `events`, `reward_breakdown`) ([#331](https://github.com/VirusHacks/AdaptiveProjectManagerEnv/issues/331)).
- **End-to-end GRPO fine-tuning run on a GPU** using `examples/grpo_train.py` ([#332](https://github.com/VirusHacks/AdaptiveProjectManagerEnv/issues/332)).

## 3. Environment & scenario design

- **Investigate solvability of `hard` and `data_platform_migration`** — verify whether 100% completion is reachable or document the bottleneck ([#333](https://github.com/VirusHacks/AdaptiveProjectManagerEnv/issues/333)).
- **Expose `cut_scope` (`scope_negotiation`) in `ProjectManagerGymEnv`** with action masking ([#334](https://github.com/VirusHacks/AdaptiveProjectManagerEnv/issues/334)).
- **Add a showcase scenario exercising optional Phase 6 mechanics** (`risk_mitigation`, `quality_tracking`, `contractor_release`, `weekends`) ([#335](https://github.com/VirusHacks/AdaptiveProjectManagerEnv/issues/335)).

## Out of scope

- Turning the simulator into a production project-management tracker (Jira/Linear replacement).
  This is a reproducible RL & decision-making benchmark.
- Silently changing step rewards or final scores without bumping `SCORING_VERSION` (see
  [`CONTRIBUTING.md`](CONTRIBUTING.md)).
