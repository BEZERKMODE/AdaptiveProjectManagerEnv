---
title: Adaptive Project Manager Environment
emoji: 📊
colorFrom: blue
colorTo: green
sdk: docker
pinned: false
app_port: 8000
base_path: /web
tags:
  - openenv
  - rl
  - project-management
---

<div align="center">

# Adaptive Project Manager Environment

**An OpenEnv reinforcement learning environment that simulates software project management under uncertainty.**

[![CI](https://github.com/VirusHacks/AdaptiveProjectManagerEnv/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/VirusHacks/AdaptiveProjectManagerEnv/actions/workflows/tests.yml)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/VirusHacks/AdaptiveProjectManagerEnv/badge)](https://scorecard.dev/viewer/?uri=github.com/VirusHacks/AdaptiveProjectManagerEnv)
[![Docs](https://img.shields.io/badge/Docs-Site-blue)](https://virushacks.github.io/AdaptiveProjectManagerEnv/)
[![OpenEnv Compatible](https://img.shields.io/badge/OpenEnv-Compatible-blue)](https://github.com/meta-pytorch/OpenEnv)
[![Python 3.10–3.14](https://img.shields.io/badge/Python-3.10--3.14-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-BSD--3-green.svg)](LICENSE)
[![HF Space](https://img.shields.io/badge/HuggingFace-Live-yellow)](https://huggingface.co/spaces/virustechhacks/adaptive-project-management)
[![Good First Issues](https://img.shields.io/github/issues/VirusHacks/AdaptiveProjectManagerEnv/good%20first%20issue?label=good%20first%20issues&color=7057ff)](https://github.com/VirusHacks/AdaptiveProjectManagerEnv/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)

[Quick Start](#quick-start) · [How It Works](#how-it-works) · [Tasks](#tasks) · [Reward System](#reward-system) · [API Reference](#api-reference) · [Documentation](#documentation-map) · [Contributing](#contributing) · [Citation](#citation)

</div>

---

## Abstract

We present the Adaptive Project Manager Environment, a reinforcement learning benchmark that casts software project management as a sequential decision problem under uncertainty. At each step an agent allocates a team to a dependency graph of tasks while facing skill mismatches, effort-estimation error, coordination overhead, cumulative burnout, technical debt and scheduled disruptions such as illness, scope change and production incidents. Episodes are scored by a multi-objective grader that combines delivery, deadline adherence, budget, team health and stakeholder satisfaction. Three scenarios of increasing difficulty separate simple heuristics from long-horizon planning: under the current scoring (version 2) a rule-based heuristic delivers the easy project (0.89) but misses the critical path on the medium (0.63) and hard (0.42) ones, leaving substantial headroom for planning and learned policies. Language-model agents can be evaluated with the included OpenAI-compatible baseline and benchmark scripts.

---

## Why This Environment Exists

Software projects fail for predictable, repeatable reasons: critical work discovered late, overloaded teams, shifting priorities, cascading delays. Existing tools track status. They do not decide what to do next.

This environment frames project management as a **sequential decision problem** and asks:

> Given the current project state, what should the manager do today?

The agent must balance five competing objectives every step: delivery speed, budget, team health, scope, and stakeholder satisfaction. No single heuristic solves all states. The best action depends on what has already happened, what is likely to happen next, and how today's choice changes tomorrow's options.

This makes it a natural fit for reinforcement learning: repeated decisions, delayed consequences, multiple conflicting goals, and changing conditions.

> Full problem analysis: [Problem.md](docs/Problem.md)

---

## How It Works

One environment step simulates one project day. The orchestrator executes in deterministic order:

```
Scheduled Events → Task Assignments → Work Execution → Burnout Update → Budget Deduction → Reward Calculation → Termination Check
```

```
┌──────────────────┐     ┌──────────────────┐     ┌──────────────────────┐
│  Agent / Policy  │ ──► │  OpenEnv API      │ ──► │  Env Orchestrator    │
│  chooses action  │     │  reset / step     │     │  deterministic order │
└────────┬─────────┘     └────────┬─────────┘     └──────────┬───────────┘
         │                        │                          │
         │                        ▼                          ▼
         │               ┌─────────────────┐         ┌───────────────┐
         │               │  ProjectState   │ ◄─────► │  Task Engine  │
         │               │  (truth source) │         │  dependencies │
         │               │                 │         │  effort calc  │
         │               │  • day, budget  │         └───────────────┘
         │               │  • tasks [ ]    │         ┌───────────────┐
         │               │  • employees [ ]│ ◄─────► │ Employee Eng  │
         │               │  • risks [ ]    │         │ burnout/skills│
         │               └────────┬────────┘         └───────────────┘
         │                        │                  ┌───────────────┐
         │                        └────────────────► │ Reward Engine │
         │                                           │ + Grader      │
         ▼                                           └───────────────┘
┌──────────────────┐
│ Observation Out  │ ◄── (obs, reward, done)
└──────────────────┘
```

**Key properties:**
- Fixed scenario seeds ensure **deterministic, reproducible** evaluation
- All state transitions follow explicit equations; the only randomness (effort uncertainty and the optional stochastic mechanics) comes from random streams seeded by the scenario
- Same action sequence always produces the same outcome

> Full system design: [Architecture.md](docs/Architecture.md)

---

## Tasks

Three difficulty levels, each modeling a real software delivery scenario. Difficulty scales through longer horizons, more dependencies, and overlapping disruptions — not just more tasks. Further hand-authored scenarios model other kinds of projects, each with a stated difficulty tier, and any number can be [generated from a seed](#generated-scenarios).

| Task | Scenario | Team | Tasks | Days | Seed | Disruptions |
|------|----------|------|-------|------|------|-------------|
| `easy` | Small Web Launch | 3 | 5 | 12 | 42 | None |
| `medium` | Startup MVP Crunch | 4 | 9 | 18 | 1337 | Employee illness (day 6), scope change (day 10) |
| `hard` | Enterprise Migration Crisis | 5 | 15+ | 22 | 9001 | Illness (day 5), production incident (day 7), compliance task (day 9), vendor delay (day 12), burnout cascade (day 15), key person risk (day 18) |
| `mobile_app_launch` (medium) | Mobile App Launch | 4 | 10+1 | 18 | 2024 | Designer out (day 4), app store privacy task due day 11 (day 7), beta crashes +2 effort (day 10); three stakeholders |
| `data_platform_migration` (hard) | Data Platform Migration | 5 | 13+1 | 22 | 7331 | Residency review due day 10 (day 4), senior data engineer out (day 8), backfill +3 effort (day 11), burnout check (day 14), platform engineer out (day 17); buy-vs-build warehouse, junior skill levels, 2-day contractor lead time |
| `security_incident_response` (medium) | Security Incident Response | 5 | 12+1 | 14 | 4040 | Second backdoor due day 6 (day 3), backend developer quarantined (day 5), corrupted backups +1 effort (day 6), burnout check (day 8); isolation due day 3, regulator notification due day 4; three stakeholders |
| `open_source_release` (easy) | Open-Source 1.0 Release | 4 | 10+1 | 16 | 1010 | Dependency CVE due day 9 (day 6), lead maintainer away (day 9); three stakeholders |

Each `step()` is one working day. After `reset()` the project is at day 0; the first step works day 1, so a project of N days gives the agent at most N steps, and a disruption listed for day d happens at the start of day d, before that day's work. Observations report the day just worked and `days_remaining = total_days - day`. An employee who is unavailable for N days misses exactly N working days.

### What Each Level Tests

- **Easy**: Can the agent handle basic dependency-aware scheduling? Start T1 and T2 in parallel to unblock T3. A strong heuristic solves this.
- **Medium**: Can the agent reason about tradeoffs? Long-running tasks (6-day payment integration) must start early. A key employee goes unavailable mid-project. Greedy shortest-task-first policies miss the deadline.
- **Hard**: Can the agent plan across overlapping crises? Six disruptions interact across 22 days: early overtime helps short-term throughput but triggers the day-15 burnout check, which halves QA productivity for 4 days and threatens the release. A production incident on day 7 demands immediate attention while the key backend developer is already unavailable. On day 18, the DevOps lead gets poached. Local heuristics fail.
- **Mobile App Launch** (medium): Does the agent tell criticality from priority? The critical store submission waits on a low-priority listing task, an app store privacy review adds a frontend task with a deadline while both frontend people are on the core screens, and three stakeholders (product, marketing, engineering) care about different tasks.
- **Data Platform Migration** (hard): Can the agent staff a long chain of scarce-skill work? Buy or build the warehouse, keep the migration chain moving while its only senior engineer is out (the junior works at 0.6 speed), and hire the contractor two days before they are needed.
- **Security Incident Response** (medium): Can the agent work to deadlines? Isolation, the regulator notification and a newly found backdoor are due on days 3, 4 and 6, long before the end, and all compete for two security people; overtime invites a burnout check.
- **Open-Source 1.0 Release** (easy): A release chain (API freeze → cleanup → migration guide → release candidate → publish) with a little friction: a dependency CVE only the part-time contributor can patch, and the lead maintainer away for two days. A sensible plan finishes early.

### Baseline Scores

Final scores under `SCORING_VERSION` 2, from `uv run python scripts/evaluate.py` (all policies, all scenarios, `--seeds 10`). The scenarios are fixed, so the deterministic policies give one episode per scenario; the random policy is the mean ± sample standard deviation over seeds 0–9.

| Policy | Easy | Medium | Hard |
|--------|------|--------|------|
| Random (seeds 0–9) | 0.310 ± 0.184 | 0.200 ± 0.061 | 0.023 ± 0.048 |
| Idle (never acts) | 0.313 | 0.275 | 0.184 |
| Heuristic | **0.893** | **0.628** | **0.425** |
| Strong agent (target, not measured) | 0.95+ | 0.75–0.85 | 0.55–0.70 |

The heuristic delivers everything on easy (5/5 tasks, a day early) but misses the critical path on medium (6/9 tasks) and hard (8/17), so it earns no deadline credit there; on hard its team also ends tired (average burnout 0.43) and stakeholder satisfaction falls to 0.33. Idle shows the floor: doing nothing keeps the budget and the team intact and still scores 0.18–0.31. Random actions do no better than nothing on easy and worse on medium and hard: in 26 of the 30 random episodes the team burns out until it collapses, which ends the project early (the remaining days are settled with no progress) and loses the team-health and satisfaction credit that idling keeps. The gap between the heuristic and the strong-agent target, largest on hard, is the headroom this benchmark is designed to measure.

**More scenarios.** The same run on the hand-authored scenarios added after the original three ([Tasks.md](docs/Tasks.md) has each one's details):

| Policy | Mobile App Launch (medium) | Data Platform Migration (hard) | Security Incident Response (medium) | Open-Source 1.0 Release (easy) |
|--------|------|------|------|------|
| Random (seeds 0–9) | 0.189 ± 0.032 | 0.177 ± 0.033 | 0.229 ± 0.039 | 0.192 ± 0.059 |
| Idle (never acts) | 0.269 | 0.266 | 0.288 | 0.280 |
| Heuristic | **0.551** | **0.541** | **0.609** | **0.896** |

**LLM agents.** No LLM has been benchmarked under the current scoring yet; [docs/LEADERBOARD.md](docs/LEADERBOARD.md) lists benchmarked agents and `scripts/benchmark.py` adds models (see [Benchmark models and the leaderboard](#benchmark-models-and-the-leaderboard)). The one earlier LLM run (Qwen 2.5-72B via `inference.py`: 0.91 easy, 0.65 medium, 0.30 hard) predates scoring versions (implicitly `SCORING_VERSION` 1, see the [CHANGELOG](CHANGELOG.md)), used an older prompt and did not report heuristic fallbacks, so it is **not comparable** with the tables above; it is kept only for the record.

### Generated Scenarios

Besides the hand-authored scenarios, `apm_env/tasks/generator.py` generates a whole project from a seed: a task dependency graph (each task may depend on earlier ones, so it is acyclic; its longest chain of effort is the critical path), a team whose skills between them cover every task, a contractor who backs up the team's single points of failure, a timeline and budget sized from the work, and scheduled disruptions (illness, effort growth, an urgent task with a deadline, a burnout check), each forecast by a risk it names with `risk_id`. Every generated scenario goes through the same loader and validation as the YAML files.

| Task id | Tasks | Team | Dependency density | Disruptions | Slack | Budget margin |
|---------|-------|------|--------------------|-------------|-------|---------------|
| `generated_easy` | 5–7 | 3 | 0.25 | 0 | 50% | 30% |
| `generated_medium` (alias `generated`) | 8–10 | 4 | 0.30 | 2 | 30% | 20% |
| `generated_hard` | 12–15 | 5 | 0.35 | 5 | 5% | 10% |
| `generated_expert` | 16–20 | 5–6 | 0.50 | 8 | 0% | 5% |

For these task ids **`reset(seed=N)` is honoured**: it generates scenario N (scenario 0 without a seed), with no warning. The seed is also the scenario's own seed, which drives effort uncertainty and the other random mechanics, so the same seed gives the same project and, for the same actions, the same trajectory. Fixed scenarios still ignore a seed and warn. Slack is the deadline's margin over an estimate of the shortest schedule (the larger of the critical path's effort and the total effort spread over the team, both inflated for ramp-up, effort uncertainty and rest), plus a day per disruption. Generated scenarios are scored by the base grader; `generated_medium`, `generated_hard` and `generated_expert` have technical debt, like the hand-authored medium and hard scenarios (the `technical_debt` knob overrides it). The **expert** preset goes past hard on every knob and adds three of the hand-authored scenarios' traps: half the team are juniors (proficiency 0.6 in all their skills, `junior_share` / `junior_level`), team-wide communication overhead (`communication_overhead` 0.02) and a contractor who arrives two days after hiring (`contractor_lead_time` 2). Its deadline estimate accounts for the juniors and the communication cost (each critical task's effort over the best level anyone has in its skill, the total over the team's summed mean levels times the communication factor), so with no slack the schedule is tight rather than impossible; the other presets' estimates, and their scenarios, are unchanged. `/tasks` lists them with `"seeded": true` and the figures of seed 0.

```python
from apm_env.tasks.generator import generate_scenario

config = generate_scenario(seed=7, difficulty="hard")  # a scenario config dict
config = generate_scenario(
    seed=7, difficulty="easy", num_tasks=12, disruptions=3
)  # knobs override the preset
obs = AdaptiveProjectManagerEnv().reset(task_id="generated_hard", seed=7)  # play it
```

### Curriculum

`apm_env/tasks/curriculum.py` orders every hand-authored scenario and every generator preset into four stages, easy to expert (`CURRICULUM`, `curriculum_task_ids()`); within a stage, entries are ordered by the heuristic's score. Train on a stage until the agent does well, then move on (generated entries with many train seeds).

| Stage | Task ids, in order | Heuristic (stage mean) | Idle | Random |
|-------|--------------------|-----------------------:|-----:|-------:|
| easy | `open_source_release`, `easy`, `generated_easy` | 0.863 | 0.294 | 0.310 |
| medium | `generated_medium`, `medium`, `security_incident_response`, `mobile_app_launch` | 0.636 | 0.276 | 0.228 |
| hard | `generated_hard`, `data_platform_migration`, `hard` | 0.537 | 0.237 | 0.125 |
| expert | `generated_expert` | 0.493 | 0.258 | 0.111 |

A stage's score is the mean of its entries' scores; a generated entry is averaged over the first 20 held-out (test-split) projects, a fixed one is its usual baseline. Reproduce with `uv run python scripts/evaluate.py --curriculum` (`--split` and `--n` pick the generated projects; it prints the per-scenario table and the per-stage means). Difficulty is measured, not just labelled: `tests/test_curriculum.py` checks that the heuristic's stage mean falls from each stage to the next (by at least 0.03, over 10 held-out projects per generated entry) and that the fixed entries of a stage are in score order. It is **not** monotone entry by entry across stages: generated projects have no designed traps (the team covers every skill, there are no single points of failure), so `generated_hard` (0.645) is easier for the heuristic than the hand-authored medium-tier scenarios (0.551–0.628). Idle doesn't fall monotonically either (it scores what a project pays for doing nothing, not how hard it is to do well).

**Expert baselines** (`generated_expert`, 20 held-out projects; a separate table, also in [docs/LEADERBOARD.md](docs/LEADERBOARD.md), not part of the main tables or their means):

| Policy | `generated_expert` |
|--------|------|
| Random | 0.111 ± 0.030 |
| Idle (never acts) | 0.258 ± 0.000 |
| Heuristic | **0.493 ± 0.081** |

The heuristic scores 0.645 on `generated_hard` over the same seeds, so expert costs it about 0.15 (its best expert project scores 0.766, its best hard one 0.876).

### Solvability and best known scores

`apm_env/solvers/beam.py` is a planner that searches the real environment: the fixed scenarios are deterministic, so a sequence of actions always plays out the same way. It runs a beam search day by day over a reduced action space (each day a handful of complete plans: which available employee works on which workable task, built by a list scheduler that orders tasks by their remaining critical chain with randomised priorities, team sizes and rest thresholds, plus the heuristic's own action; contingencies limited to none, overtime, hiring the contractor and, when the budget runs low, emergency funding), rates each child by playing it to the end with three rollout policies, and keeps the best few. It runs once ranking by final score and once ranking by undelivered effort, which looks for a plan that delivers everything.

`uv run python scripts/solve.py` runs it on every scenario and writes `docs/best_known_scores.json`, including the action sequences, so every claim can be replayed (`apm_env.solvers.replay`); `tests/test_solver.py` replays them, and also runs the planner itself with a small beam to find a completing plan for each completable scenario (a few seconds).

| Scenario | Completable? | Best known score (lower bound) | Heuristic | Beam (width, random candidates) | Runtime |
|---|---|---:|---:|---|---:|
| `easy` | yes (score 0.936) | 0.936 | 0.893 | 16, 16 | 6 s |
| `medium` | yes (score 0.962) | 0.962 | 0.628 | 16, 16 | 26 s |
| `hard` | not shown (6.4 effort left at best) | 0.566 | 0.425 | 16, 16 | 80 s |
| `mobile_app_launch` | yes (score 0.914) | 0.914 | 0.551 | 16, 16 | 28 s |
| `data_platform_migration` | not shown (1.5 effort left at best) | 0.605 | 0.541 | 16, 16 | 57 s |
| `security_incident_response` | yes (score 0.872) | 0.872 | 0.609 | 16, 16 | 27 s |
| `open_source_release` | yes (score 0.932) | 0.932 | 0.896 | 16, 16 | 19 s |

**Completable** means the planner found a sequence that delivers every in-scope task before the deadline (cancelled buy-vs-build alternatives aside), with the score of the best such sequence; it proves the scenario can be finished. "Not shown" is not a proof of the opposite: for `hard` and `data_platform_migration` no completing sequence has been found yet (the figure is the least effort any episode the search played left undelivered). The **best known score** is the best final score of any sequence found, a **lower bound on the optimum**, not the optimum: the search tries a few dozen plans a day out of an enormous action space. The gap to the heuristic (largest on `medium` and `mobile_app_launch`, about 0.35) is headroom that planning alone can reach.

> Full task specifications: [Tasks.md](docs/Tasks.md)

---

## Core Mechanics

### Team Burnout

Every employee tracks a burnout value in [0, 1]. Each day of work increases burnout. Rest decreases it.

```
burnout += 0.15 × workload − 0.05 × rest
if overtime: burnout += 0.10
if burnout > 0.8: productivity × 0.5
```

This creates a fundamental tradeoff: pushing the team harder today risks lower output tomorrow. Overtime on day 3 can cause a productivity collapse on day 10. The agent must learn to manage team health across the full episode, not just maximize immediate throughput.

**Days off.** Assignments persist, so an employee on a task keeps working (and burning out) until it is done. The action's `rest` list gives employees the day off: a rested employee does no work that day (assignments for them are rejected), keeps their task (no ramp-up when they return the next day), is still paid, and recovers 0.15 burnout (`rest_recovery_rate`) instead of an idle day's 0.05. A day off earns no reward; its cost is the lost day of work. Rest is always available and changes nothing unless used (an empty list is the default), so it needs no option.

### Skill Matching and Coordination

Each task requires a specific skill. Assigning an exact-match employee yields 1.0 productivity. An employee with a related skill (a partial match, e.g. `testing` for a `qa` task; the pairs are listed in `apm_env/tasks/skills.py`) yields 0.5. No match yields 0.0.

Multiple employees can work on the same task, but coordination overhead applies:

```
productivity = Σ(skill_scores) × 1 / (1 + 0.15 × (n_assigned − 1))
```

| Team Size | Effective Output |
|-----------|-----------------|
| 1 | 1.00× |
| 2 | 1.74× |
| 3 | 2.31× |

This forces a planning decision: concentrate people on one blocker, or distribute them across multiple tasks?

**Proficiency levels (optional).** A scenario can give an employee a level from 0 to 1 in any of their skills (`skill_levels`, e.g. `{backend: 0.6}`). A skill's credit for a task (1.0 exact, 0.5 related) is multiplied by its level, and the employee contributes the best credit any of their skills gives: a backend developer at 0.6 works at 0.6 on a backend task and 0.3 on an api task. A skill without a level counts as 1.0, so employees without levels, as in every shipped scenario, match exactly as above. Levels also count for technical-debt quality (a finished task below 0.5 can spawn a bug); the skill-match reward still only asks for the exact skill. Levels must be for the employee's own skills and between 0 and 1 (checked when the scenario loads). With the optional `skill_practice` mechanic (see [Optional Mechanics](#optional-mechanics)) levels rise as employees work.

### Additional Mechanics

| Mechanic | Behaviour |
|----------|-----------|
| Ramp-up cost | An employee works at 50% productivity on their first day on a new task (context switching). |
| Effort uncertainty | When a task starts, its true effort is revealed as 0.8×–1.4× the estimate, drawn from a random stream seeded from the scenario's seed (each random mechanic has its own stream). |
| Technical debt (medium- and hard-tier scenarios) | A task finished by one person with no skill match, or with only a partial match while overtime is active, spawns a bug-fix task 2–4 days later. A scenario turns it on with `sim_config: {technical_debt: true}`: `medium`, `hard`, `mobile_app_launch`, `data_platform_migration`, `security_incident_response` and the `generated_medium` / `generated_hard` presets do; `easy`, `open_source_release` and `generated_easy` don't. Aliases play exactly like their canonical ids. |
| Pair-programming immunity | Tasks completed by two or more people never spawn technical-debt bugs, offsetting the coordination overhead. |
| Buy vs. build (hard) | Two mutually exclusive tasks offer alternative paths; completing one cancels the other and rewires downstream dependencies. |
| Daily cost | Each available employee costs `daily_burn_rate / team size` per day, so a full team costs the scenario's burn rate and absent employees cost nothing. A contractor adds 50% of the burn rate per day; overtime adds 30% of the day's staff cost. |
| Early termination | Episodes end early on budget exhaustion, full-team burnout collapse (all available employees ≥ 0.9), deadlock or stall. Such a failure doesn't freeze the score: the remaining days up to the deadline are settled as days with no progress (the current team's running costs are charged and stakeholder satisfaction keeps falling behind schedule; burnout stays as it is) before grading, so failing early never grades better than failing late. The final observation's `settlement` field and message report it. |

### Scheduled Events

Medium and hard tasks include deterministic disruptions at specific days:

| Event Type | Example | Impact |
|------------|---------|--------|
| Employee absence | Backend lead sick for 3 days | Critical skill unavailable |
| Production incident | Urgent hotfix injected on day 7 | Must triage immediately or lose stakeholder satisfaction |
| Scope change | Payment integration needs +2 days effort | Deadline pressure increases |
| Compliance requirement | New mandatory audit task injected | Scope grows mid-project |
| Vendor delay | External integration delayed +3 days | Blocking dependency extends |
| Burnout cascade | If team burnout > 0.6, QA productivity halves for 4 days | Delayed consequence of overwork |
| Key person risk | DevOps lead poached, unavailable 2 days | Late-project capacity loss |

Events are seeded, so they occur on the same day every run. The agent must learn to anticipate and mitigate them. (With the optional `stochastic_risks` mechanic, see [Optional Mechanics](#optional-mechanics), a risk's events happen only with the risk's probability.)

### Contingency Actions

Beyond task assignments, the agent can take strategic actions with long-term consequences:

| Action | Effect | Cost |
|--------|--------|------|
| `none` | Normal execution | — |
| `request_overtime` | +20% productivity | Increases burnout faster |
| `hire_contractor` | Adds a contractor (0.8 productivity, skills set per scenario) | Depletes budget |
| `defer_low_priority_work` | Marks unfinished low-priority tasks `deferred` (one-time) and frees their employees | Deferred work counts as undelivered in the completion score |
| `request_emergency_funding` | Adds $20,000 to the budget (one-time; later requests are refused at no cost) | Stakeholder satisfaction −0.15; the budget score still uses the original budget |

These are high-impact choices. Using overtime early may prevent a delay, but the accumulated burnout can trigger cascade failures later. Hiring a contractor saves time but consumes budget that affects the final score.

Deferring is an explicit scope cut. A `deferred` task can't be assigned or restarted, isn't counted as blocked or overdue, and doesn't keep the episode running: once everything else is done or cancelled, the episode ends early, which earns the deadline score's early-finish bonus and saves budget. The work is not forgiven, though. Deferred tasks stay in `project_completion` and in the grader's completion score as undone, so deferring never raises the completion score; it trades that task's completion credit for focus and an earlier finish. Tasks that depend on a deferred task stay blocked. (A `cancelled` task, the buy-vs-build alternative not taken, is different: it drops out of completion totals entirely. A `dropped` task, cut with the optional `scope_negotiation` mechanic, is scored like a deferred one.)

### Escalating Tasks

`reprioritized_tasks` raises tasks to `critical` priority and puts them on the critical path. Escalation is limited to **3 tasks per episode** (`MAX_REPRIORITIZATIONS`): it is for flagging the few tasks that matter right now, for example to keep a low-priority task from being deferred, not for making everything critical. Only unresolved tasks that aren't critical yet can be escalated; already-critical tasks and repeats don't use up the limit, and rejected escalations are reported in the observation message. An escalated task is treated as critical from then on (it can be overdue against the project deadline and counts toward stakeholder progress), but it is still rewarded and graded by its original priority.

### Optional Mechanics

Some mechanics are off by default, so the three shipped scenarios, their scores and the golden trajectories are unchanged. A scenario turns one on in its `sim_config` (the same mapping that overrides the tuning constants), for example:

```yaml
sim_config:
  stochastic_risks: true
```

| Option | Default | Behaviour when on |
|--------|---------|-------------------|
| `stochastic_risks` | `false` | Each risk happens on its `trigger_day` with its `probability`, drawn from its own random stream seeded from the scenario's seed (so a scenario's outcomes are the same every episode, whatever the agent does). A risk that happens is marked `triggered`; one that doesn't is reported in the message ("did not materialize") and the scheduled events linked to it are skipped. Events linked to no risk always happen. |
| `risk_mitigation` | `false` | The action's `mitigate_risks` lists risk ids to mitigate that day. A risk can be mitigated once, before its `trigger_day` (that day's events happen before the agent acts), if a scheduled event is linked to it and the budget covers `risk_mitigation_cost` (default $5,000). It is then marked `mitigated`, and its linked events keep `risk_mitigation_impact` (default 0.5) of their impact: an absence lasts that share of its days, rounded down (0 days: no absence); an effort increase and an added task's effort are scaled; a burnout check's slowdown (1 − `productivity_penalty`) is scaled; an impact of 0 prevents the events. Mitigation earns no reward and doesn't change whether a stochastic risk happens. With the option off, requests are refused at no cost (reported in the message). |
| `skill_practice` | `false` | Each day an employee works on a task (available and assigned), their proficiency level in its required skill rises by `skill_practice_rate` (default 0.02) up to `skill_practice_cap` (default 1.0), counting from the next day. Only skills with a level (see [Proficiency levels](#skill-matching-and-coordination)) change; skills without one are already at 1.0, related-skill work trains nothing, and a level above the cap is left alone. Deterministic, and no reward term depends on it. |
| `contractor_lead_time` | `0` | A contractor hired with `hire_contractor` starts working this many days later (hired on day d, they join at the start of day d + N). The fee is paid at once; the daily cost starts on arrival. Until then the contractor is not on the team (assignments to `contractor_1` are rejected); the hiring message and `ProjectState.contractor_arrival_day` give the day. With 0 they work the day they are hired, as before. |
| `contractor_release` | `false` | The action's `release_contractor: true` lets the contractor go: they leave their task and the team at once, so they neither work nor cost anything from that day and stop counting toward team burnout. A contractor who hasn't started yet doesn't come. The fee isn't refunded and hiring stays once per episode. With the option off the request is refused at no cost (reported in the message). |
| `scope_negotiation` | `false` | The action's `cut_scope` lists tasks to negotiate out of the project. Only an unfinished task off the critical path (escalated tasks count) that no unfinished task depends on can be cut. It becomes `dropped`: no further work, its employees are freed (and can be assigned the same day), and it counts as undelivered, like a deferred task: no completion credit, not even for work already done on it. Each cut costs stakeholder satisfaction: `scope_cut_satisfaction_cost` (default 0.1) × the priority share (critical 1, high 0.75, medium 0.5, low 0.25, by the original priority) × the share of the task not yet worked; cutting a started task is a split (the work done is delivered and only the rest costs). A project with dropped tasks earns no early-finish bonus (deadline score at most 0.8). So a cut never raises the score over doing the work; its use is freeing people for the critical path. No reward term; with the option off requests are refused at no cost. |
| `quality_tracking` | `false` | Each day of work on a task has a quality from 0 to 1: the workers' mean skill match (× `quality_burnout_factor`, 0.7, for a worker above 0.8 burnout), × `quality_overtime_factor` (0.8) on an overtime day; with 2+ people on the task, review recovers `quality_pair_bonus` (50%) of what is missing. A done task's `quality` is the average over its work, weighted by the work done each day, and the observation's `quality` field reports `work_quality`, the effort-weighted quality delivered so far. At release (the end of the episode) each done task escapes a bug with probability (1 − quality) × `quality_bug_rate` (1.0), drawn from its own seeded random stream (so better quality never produces more bugs); the **quality score** is the share of the delivered effort that shipped clean (0 if nothing was delivered). The final observation's `quality` adds `escaped_bugs`, `quality_score` and `quality_weight`, and **the final score includes it**: 0.9 × the usual score + 0.1 × the quality score, before the scenario's adjustments (a scenario-level rule in `apm_env/graders/base_grader.py`; shipped scenarios are unaffected, so `SCORING_VERSION` stays 2). Technical debt (bug tasks during the episode) works as before. |
| `partial_observability` | `false` | Observations show estimates instead of the truth. Each task's effort, original and remaining, is shown × a factor drawn once per task from [1 − `observation_noise`, 1 + `observation_noise`] (default 0.25; from the task's own seeded random stream), the same factor every day, so the estimate is consistent but its scale unknown; `project_completion` and the effort figures in messages (the reveal when a task starts, effort increases) use the same estimates, and a scenario's own effort-increase message, which may state the true amount, is replaced by the estimated one. Risks are hidden until they happen (then shown without their scenario-written `impact` text); a stochastic risk that doesn't happen is never mentioned, and mitigating a hidden risk is rejected exactly like an unknown id. A split's delivered share isn't reported. The simulation, the step reward and the grader use the true values: the same actions give the same outcome and score with the option on or off (tested), and no observation field, message, reward breakdown or metadata contains a true effort (tested). What the agent can still infer from how things evolve (e.g. when a task finishes, or how satisfaction moves) is part of the game. |
| `weekends` | `false` | A 7-day calendar: project day d is day ((d − 1) mod 7) + 1 of its week, and the `weekend_days` (default `[6, 7]`: project days 6, 7, 13, 14, ...) are not worked. A weekend step makes no progress (ramp-up isn't used up), everyone at work recovers `rest_recovery_rate` (0.15) burnout, overtime is refused, and running costs are `weekend_cost_share` (default 0) of a working day's, also when a failure's remaining days are settled. Weekend days still count toward `total_days`, scheduled events and their risks still happen, the step reward is computed as usual, and the agent can still act (assignments take effect for the next working day; the message says it is a weekend). Stakeholders measure the schedule in working days (expected progress = working days so far / working days to the deadline). |
| `communication_overhead` | `0` | A team-wide cost of communication that grows with the number of people working, on top of the per-task coordination factor: each day all work is multiplied by 1 / (1 + rate × n(n−1)/2), where n is the number of people working that day (available and assigned to a task in progress) and n(n−1)/2 the number of channels between them. With 0.02, 3 people work at 94%, 5 at 83%, 8 at 64%. Idle, resting and absent people don't count, so a smaller team in parallel can outpace a larger one. |

**Several stakeholders (scenario key).** Instead of the single implicit stakeholder who tracks the critical path, a scenario may define `stakeholders` (top level, next to `risks`), each with an `id`, a `name`, an `influence` (default 1) and `tasks`, a mapping of the task ids they care about (including tasks added by events) to positive weights; an optional `satisfaction` sets where they start (default 1.0):

```yaml
stakeholders:
  - id: sales
    name: Head of Sales
    influence: 2
    tasks: {task_3: 2, task_5: 1}
  - id: platform
    name: Head of Platform
    tasks: {task_2: 1, task_4: 1}
```

Each stakeholder's satisfaction follows their own progress (their weight × estimated effort of the tasks delivered, over all they weight) by the usual daily rule (+0.02 on schedule, −0.1 × the gap behind it), so stakeholders who care about different work pull the plan in different directions. The project's `stakeholder_satisfaction`, which the grader uses, is the influence-weighted mean of theirs. Emergency funding lowers every stakeholder; a scope cut lowers the stakeholders who weight the cut task (everyone if nobody does). The observation's `stakeholders` lists them with their current satisfaction, and the LLM prompt describes and lists them. Without the key nothing changes (validated: unique ids, known tasks, positive weights and influence).

**How events link to risks.** A scheduled event may name its risk with `risk_id` (the risk must exist, have a `trigger_day`, and the event can't be before it; one risk can have several events, including later follow-ups). An event without `risk_id` belongs to the one risk whose `trigger_day` is the event's day, if there is exactly one; otherwise it belongs to no risk. The shipped scenarios use the implicit link (one risk and one event per day). The rule is `apm_env/tasks/risks.py`.

When the LLM baseline (`inference.py`) runs in process, its system prompt describes the optional mechanics the scenario turns on; the default prompt describes none.

---

## Reward System

The reward has two components: **dense step rewards** that shape daily behavior, and a **terminal score** that evaluates the overall project outcome. This prevents both sparse-reward failure (agent cannot learn) and reward hacking (agent games local signals while ignoring final outcome).

### Step Reward

```
D_raw = 5·Ccrit + 2·Cnorm + 1·Unblocked + 1.5·Downstream + 0.5·Umatch − 0.25 − 3·Overdue − Pburnout − 0.5·Reassign
T_raw = 800 · final_score on the final step, else 0
R_raw = D_raw + T_raw
R     = clip(D_raw / 40, −1, 1) + T_raw / 40
```

The final step pays a terminal reward of 20 × the final score on top of its dense reward, unclipped, so the return ranks episodes like the grader: the dense terms alone let policies that score lower collect more reward (escalating everything on hard earned more than the heuristic while scoring half as much). See [docs/Reward_Design.md](docs/Reward_Design.md), "Terminal Reward", for how the weight was chosen. Every step's `R` is in [−1, 1] except the final one's, which is in [−1, 21].

The agent receives `R`; the unscaled `R_raw` is reported too, as the observation's `raw_reward` field (and `metadata["raw_reward"]`). The divisor 40 comes from measuring the dense `D_raw` over heuristic, idle and random rollouts of every scenario (`python scripts/reward_distribution.py`): it ranged from −6.5 to +34.6, so no measured step reaches the clip and the return stays proportional to the sum of raw rewards.

| Component | Value | Purpose |
|-----------|-------|---------|
| Complete critical task | +5.0 | Prioritize the critical path |
| Complete normal task | +2.0 | Reward general progress |
| Unblock a task | +1.0 per task | Reward clearing dependencies |
| Critical-path bonus | +1.5 × downstream task count | Unblock deep dependencies first |
| Skill-matched assignment | +0.5 per accepted assignment that puts an employee on a new task (or gives an idle employee work); rejected, repeated and restated assignments (keeping an employee on their current task) earn nothing, and an employee listed on several tasks counts once (the last accepted assignment takes effect) | Reward good resource allocation |
| Time cost per day | −0.25 | Discourage stalling |
| Overdue critical-path task | −3.0 each, every day it is unresolved after its `deadline_day` (the project deadline if it has none) | Penalize missed deadlines |
| Burnout penalty | −(avg − 0.6) × 2 when average burnout > 0.6 | Protect team sustainability |
| Reassignment away from an unfinished task | −0.5 per employee moved by an accepted assignment (rejected and repeated assignments aren't penalized) | Discourage thrashing |
| Terminal score (final step only) | +800 × final score (raw; +20 × final score scaled, not clipped) | Make the return follow the final score |

Every observation reports the components separately in `reward_breakdown` (also in `metadata["reward_breakdown"]`), keyed `completion`, `unblock`, `critical_path_bonus`, `skill_match`, `time_cost`, `overdue`, `burnout`, `reassignment` and `terminal_score` (0 except on the final step). Penalties are negative and the components sum to `raw_reward`.

The values above are the tuning defaults in `apm_env/tasks/sim_config.py`, exposed as class constants on `AdaptiveProjectManagerEnv` in `apm_env/server/environment.py` (the reward itself is computed in `apm_env/server/engine/rewards.py`). Known loopholes in the current shaping are listed under [Limitations](#limitations).

### Terminal Score (Grader)

At episode end, the grader computes a normalized score in [0.0, 1.0]:

```
Score = 0.35 × Completion + 0.25 × Deadline + 0.15 × Budget + 0.15 × TeamHealth + 0.10 × Satisfaction
```

Each component is normalized to [0, 1]. Completion is weighted by priority (critical 4, high 3, medium 2, low 1). Priorities and the critical path are always the scenario's own (`original_priority`, `original_is_critical_path`): escalating a task changes neither its completion weight, nor the deadline check, nor its step-reward completion bonus. The deadline component is 0 unless every critical-path task is done; then it is 0.8 plus an early-finish bonus of up to 0.2 (unused days / total days; days settled after a failure count as used; no bonus once tasks were cut with the optional scope negotiation). Episodes never run past the deadline, so there is no separate lateness penalty. The budget component is measured against the scenario's original budget (`budget_original`): 0.7 plus up to 0.3 for savings when under it, and 0.7 minus the overspend ratio when over it. Emergency funding raises `budget_total` so the project can keep going, but never raises the budget score. Satisfaction starts at 1.0 and is updated every day: it rises by 0.02 (up to 1.0) when the delivered share of the scenario's critical path, weighted by each task's estimated effort, keeps up with the share of the timeline used, and otherwise falls by 0.1 × the gap; a scenario without critical-path tasks is judged on all its tasks. With the optional `quality_tracking` mechanic the score is 0.9 × this + 0.1 × a quality score (see [Optional Mechanics](#optional-mechanics)). The weights reflect real PM priorities: delivery matters most, but burning the team or blowing the budget produces a lower score even with 100% task completion.

The step reward and terminal grader are intentionally aligned: optimizing step rewards should also optimize the final score. This prevents the common failure where an agent learns to maximize intermediate rewards while producing poor final outcomes.

### Scoring Version

Every observation carries `scoring_version`, both as a top-level field (which survives the HTTP/WebSocket transport, where OpenEnv drops `metadata`) and in `metadata` (defined once as `SCORING_VERSION` in `apm_env/graders/version.py`). Any change that alters step rewards or final scores bumps it, so results produced under different rules are never compared by mistake: report the version next to any score you publish. The scoring before versioning existed is implicitly version 1. Version 2 is the first versioned release and covers all the score-changing fixes made before it was published; `apm_env/graders/version.py` lists them.

> Full reward rationale, edge cases, and anti-hacking analysis: [Reward_Design.md](docs/Reward_Design.md)

---

## API Reference

### Action Space

```python
class ProjectAction(BaseModel):
    assignments: List[Assignment]  # Employee-to-task assignments
    reprioritized_tasks: List[str]  # Tasks to escalate to critical (max 3 per episode)
    contingency_action: Literal[
        "none",
        "request_overtime",
        "hire_contractor",
        "defer_low_priority_work",
        "request_emergency_funding",
    ]
    rest: List[str] = []  # Employees to give today off (see Team Burnout)
    release_contractor: bool = False  # Let the contractor go (optional contractor_release mechanic)
    cut_scope: List[str] = []  # Tasks to cut from the scope (optional scope_negotiation mechanic)
    mitigate_risks: List[str] = []  # Risks to mitigate (optional risk_mitigation mechanic)


class Assignment(BaseModel):
    employee_id: str
    task_id: str
```

### Observation Space

```python
class ProjectObservation(BaseModel):
    day: int  # Last working day completed (0 right after reset)
    days_remaining: int  # Working days left: total_days - day
    budget_remaining: float  # Remaining budget
    project_completion: float  # Overall completion (0.0–1.0)
    blocked_tasks: int  # Tasks that cannot proceed
    overdue_tasks: int  # Unresolved tasks whose deadline_day has passed
    average_burnout: float  # Team health (0.0–1.0)
    tasks: List[TaskState]  # Full task details
    employees: List[EmployeeState]  # Full employee details
    risks: List[RiskState]  # Active risks
    stakeholders: List[StakeholderState]  # Scenario-defined stakeholders, if any (else [])
    message: str  # Recent events
    done: bool  # Episode complete
    reward: float  # Step reward: clip(dense raw / 40, -1, 1), + 20 x final_score on the final step
    raw_reward: float  # Unscaled step reward (0 right after reset)
    reward_breakdown: Dict[str, float]  # raw_reward per component; sums to raw_reward
    final_score: Optional[float]  # Grader score, set on the final observation
    settlement: Optional[Dict]  # Set when a failure ended the episode early (see Early termination)
    quality: Optional[Dict]  # Work quality and escaped bugs (optional quality_tracking mechanic)
    scoring_version: str  # Version of the reward and grading rules
```

### State Models

```python
class TaskState(BaseModel):
    id: str
    priority: Literal["low", "medium", "high", "critical"]
    status: Literal["todo", "in_progress", "blocked", "done", "cancelled", "deferred", "dropped"]
    required_skill: str
    remaining_effort: float  # Continuous: tracks long-running work
    dependencies: List[str]
    is_critical_path: bool
    original_priority: str  # Scenario-defined priority, used for scoring
    original_is_critical_path: bool  # Scenario-defined critical flag, used for scoring
    quality: Optional[float]  # Quality of the delivered work (optional quality_tracking mechanic)


class EmployeeState(BaseModel):
    id: str
    skills: List[str]
    skill_levels: Dict[str, float]  # Optional proficiency (0–1) per skill; {} = all at 1.0
    available: bool
    assigned_task_id: Optional[str]
    workload: float  # 0.0–1.0
    burnout: float  # 0.0–1.0, >0.8 halves productivity
```

> Complete state/action design rationale: [State_Actions.md](docs/State_Actions.md)

### HTTP Endpoints

Besides OpenEnv's standard routes (`POST /reset`, `POST /step`, `GET /state`, `GET /schema`, `GET /metadata`, `GET /health`, `WS /ws`, the Gradio UI at `/web`; interactive docs at `/docs`), the server adds:

| Endpoint | Returns |
|----------|---------|
| `GET /tasks` | Every scenario once: canonical `task_id` and its `aliases`, `name`, `team_size`, `task_count` (including tasks added by events; `initial_task_count` without them), `total_days`, number of scheduled `events`, starting `budget` |
| `GET /version` | Distribution `name`, `env_name`, package `version` and `scoring_version` (quote both versions next to any published score) |
| `GET /dashboard` | Redirect (307) to the Mission Control dashboard, the Gradio UI at `/web/` (its "Custom" tab) |

An unknown `task_id` in `POST /reset` is a `422` whose body names the valid ids (`{"detail": "Unknown task_id 'nope'. Available: easy, small_web_launch, ...", "task_id": "nope", "available": [...]}`); over the WebSocket it is an `error` message with the same text, and the session stays open.

`POST /step` over plain HTTP cannot continue an episode: OpenEnv's HTTP endpoints build a fresh environment for every request, so there is never an episode to step. Such a request is a `409` whose `detail` says so and points to the WebSocket session API (`WS /ws`, as used by `AdaptiveProjectManagerClient`), which keeps one environment per connection for multi-step episodes. `POST /reset` alone works over HTTP (for example, to look at a scenario's first observation).

```console
$ curl -s localhost:8000/tasks
{"tasks": [{"task_id": "easy", "aliases": ["small_web_launch"], "name": "Small Web Launch",
            "team_size": 3, "task_count": 5, "initial_task_count": 5, "total_days": 12,
            "events": 0, "budget": 50000.0},
           ...
           {"task_id": "hard", "aliases": ["enterprise_migration_crisis"],
            "name": "Enterprise Migration Crisis", "team_size": 5, "task_count": 17,
            "initial_task_count": 15, "total_days": 22, "events": 6, "budget": 130000.0}]}
$ curl -s localhost:8000/version
{"name": "openenv-adaptive-project-manager", "env_name": "adaptive-project-manager",
 "version": "0.1.0", "scoring_version": "2"}
```

---

## Quick Start

### Prerequisites

Python 3.10 to 3.14 is supported (3.12 is the default, pinned in `.python-version`).
Python 3.15+ is not supported yet: some dependencies (e.g. `rpds-py`) have no wheels for it and fail to build.

```bash
git clone https://github.com/VirusHacks/AdaptiveProjectManagerEnv.git && cd AdaptiveProjectManagerEnv
uv sync  # or: pip install -e .
```

### Run Inference

```bash
cp .env.example .env  # Set HF_TOKEN, API_BASE_URL, MODEL_NAME
uv run python inference.py
```

**Required environment variables:**
```
HF_TOKEN=your_hugging_face_token
API_BASE_URL=https://router.huggingface.co/v1
MODEL_NAME=Qwen/Qwen2.5-72B-Instruct
```

Where the environment runs: with `LOCAL_IMAGE_NAME` (or `IMAGE_NAME`) set, as in `.env.example`, each run starts a container from that image (build it first: `docker build -t adaptive-project-manager:latest .`), which is how OpenEnv submissions are run; with neither set, the environment runs in the same process and no Docker is needed. `--in-process` and `--docker` override this either way. The simulation is identical; in-process, an episode cut short by `--max-steps` can also be graded.

`API_BASE_URL` and `MODEL_NAME` are the defaults for `--base-url` and `--model`. Other options: `--temperature` (0.3), `--max-tokens` (500), `--timeout` seconds per request (60), `--retries` (3; timeouts, connection errors, 408/409/429 and 5xx responses are retried after 1s, 2s, 4s, ..., up to 30s), `--tasks` (easy medium hard) and `--max-steps` (50; an episode still running then is scored by the grader on its last state). `uv run python inference.py --help` lists them all.

Replies are structured output: each request asks for JSON matching the action's schema (`response_format` of type `json_schema`, strict, generated from `ProjectAction`), and every reply is validated against `ProjectAction` with pydantic. `--response-format json_object` asks only for a JSON object, `--response-format text` for none; an endpoint that rejects the format with a 400 or 422 is switched to `text` for the rest of the run (a `[WARN]` on stderr), where the JSON is also found inside prose or a code fence.

**Output format:**
```
[START] task=easy
[STEP] day=2 action={"assignments":[{"e":"emp_1","t":"task_1"}],"contingency":"none"} reward=0.50
[STATS] task=easy steps=14 llm_actions=14 fallbacks=0 api_errors=0 parse_errors=0 retries=0
[END] task=easy score=0.96
[START] task=medium
...
[END] task=hard score=0.66
[SUMMARY] average_score=0.76 errors=0
```

`[STATS]` counts the days the LLM failed (`api_errors`) or replied with something that isn't a valid action (`parse_errors`: not JSON, or JSON that fails the schema); the heuristic policy plays those days, so a score with `fallbacks` above 0 is partly the heuristic's. Pass `--no-fallback` to fail the episode instead.

Standard output carries only these tagged lines (plus `[WARN]` for an episode graded after `--max-steps` and `[ERROR]`), so it can be parsed as is; retries and endpoint warnings go to stderr. `--verbose` also prints the CEO's post-mortem email after each episode, on stderr.

An episode that fails (the environment errors, or the LLM fails under `--no-fallback`) prints `[ERROR] task=...` and scores 0; the script then stops and exits with status 1. Pass `--keep-going` to score failed episodes 0, run the remaining tasks and exit with status 0; `errors=` in `[SUMMARY]` counts them. Without an API key (`HF_TOKEN`, `API_KEY` or `OPENAI_API_KEY`) it prints which variables to set and exits with status 2; the built-in policies need no key (`scripts/evaluate.py`).

### Evaluate the built-in policies

```bash
uv run python scripts/evaluate.py                    # heuristic, random, idle on every hand-authored scenario
uv run python scripts/evaluate.py --policies random --seeds 20 --output-dir outputs/random
```

It writes `results.json` (every episode, the summary and the scoring/package versions) and `results.csv` (per policy and scenario: mean, standard deviation, min and max of the final score and the episode length) to `outputs/evaluation/`, and prints the summary. The fixed scenarios ignore the seed, so seeds only drive stochastic policies (`random`); deterministic ones (`heuristic`, `idle`) run once per scenario.

### Measuring generalisation: train and test seeds

The [generated scenarios](#generated-scenarios) are split by seed into two disjoint ranges (`apm_env/tasks/splits.py`): **train** seeds 0–999,999 and **test** seeds 1,000,000–1,999,999. `split_seeds(split, n, offset=0)` returns consecutive seeds of a split and `split_of(seed)` says which split a seed is in. The protocol:

1. Train, tune hyperparameters and pick checkpoints using **train** seeds only (`env.reset(task_id="generated_medium", seed=s)` for `s` in `split_seeds("train", n)`). Use a slice of the train range (e.g. `offset=900_000`) as a validation set if you need one.
2. Report the held-out score on the **test** split, never used before this point:

   ```bash
   uv run python scripts/evaluate.py --split test --n 100              # heuristic, random, idle; 100 test projects per difficulty
   uv run python scripts/evaluate.py --split train --n 100             # the same on training projects, for the gap
   uv run python scripts/evaluate.py --split test --n 100 --scenarios generated_expert   # the expert preset
   ```

   With `--split`, every policy plays the first `--n` projects of the split for each scenario (`generated_easy`, `generated_medium`, `generated_hard` and `generated_expert` unless `--scenarios` names generated ones; a fixed scenario is rejected); a stochastic policy is seeded with each project's seed. The results record the split and the project seeds (`scenario_seeds`), and each episode its `scenario_seed`.
3. Quote the test mean ± standard deviation per difficulty, the train–test gap (a large gap means the agent memorised its training projects), the number of test projects, and `SCORING_VERSION`. The fixed scenarios (`easy`, `medium`, `hard`) are a further held-out check: they are never generated.

Both `scripts/evaluate.py` and `inference.py` take `--trajectories DIR` to also write every episode (observations, actions, rewards with their breakdown, final score) as JSONL; the format is in [docs/TRAJECTORIES.md](docs/TRAJECTORIES.md).

### Prompt variants and the ablation

`inference.py --prompt-features ...` adds optional sections to the daily prompt (the default is none, the baseline prompt): `dependency_graph` (for each open task, what it unblocks directly and how much work waits on it downstream), `critical_path` (the longest chain of remaining effort through the dependencies, with mutually exclusive alternatives taken at the cheaper one, against the days left), `events` (the last 3 days' messages instead of only today's) and `reward_breakdown` (the previous step's reward by component); `all` turns on all four.

`scripts/prompt_ablation.py` measures what each one is worth: it runs prompt variants × scenarios in-process through the same loop as `inference.py` and writes `results.json`/`results.csv` (per variant and scenario: score mean, standard deviation, min, max, fallbacks, parse and API errors, prompt size) to `outputs/prompt_ablation/`, with a table of each variant's mean score and its difference from the baseline.

```bash
uv run python scripts/prompt_ablation.py --dry-run --scenarios easy   # no endpoint: checks the pipeline (no-op replies)
uv run python scripts/prompt_ablation.py --model Qwen/Qwen2.5-72B-Instruct \
    --base-url https://router.huggingface.co/v1 --temperature 0 --repeats 3   # needs HF_TOKEN
```

The default variants are the baseline, each feature alone and all of them; `--variants critical_path+events ...` picks others. Use `--temperature 0` and several `--repeats`, and check the fallbacks column, before reading anything into a difference. No ablation results have been published yet.

### Benchmark models and the leaderboard

`scripts/benchmark.py` runs any number of OpenAI-compatible models (listed in a YAML file; copy `scripts/benchmark.example.yaml`) and the built-in policies on every scenario, in-process, and generates [docs/LEADERBOARD.md](docs/LEADERBOARD.md): per-scenario and mean scores, fallbacks, `SCORING_VERSION` and date for each agent, plus the settings each row was run with. The rows are kept in `docs/leaderboard.json`; a run replaces the rows it produced and keeps the others, so models can be added one at a time, and rows from another `SCORING_VERSION` are dropped.

```bash
uv run python scripts/benchmark.py --baselines-only            # heuristic, random, idle; no key needed
uv run python scripts/benchmark.py --config benchmark.yaml     # the models in the file (their API keys must be set)
uv run python scripts/benchmark.py --config benchmark.yaml --dry-run   # no endpoints; writes to outputs/benchmark/ only
```

The committed leaderboard has only the built-in policies so far; LLM rows need a run with credentials.

### Reinforcement learning (Gymnasium)

`apm_env/gym_env.py` wraps the environment as a `gymnasium.Env` for RL libraries; it needs the optional `rl` extra (`uv sync --extra rl`). `ProjectManagerGymEnv` encodes the observation as a fixed-size `Box` (tasks, employees and risks padded to `max_tasks`/`max_employees`/`max_risks` slots; the layout is in the module docstring and `observation_layout()`), the action as a `MultiDiscrete` (per employee: keep, rest or assign to a task slot; the contingency; escalation; risk mitigation; contractor release), and exposes `action_masks()` in sb3-contrib's MaskablePPO convention. Generated scenarios draw their project seed from the train split (or `split="test"`), so a fixed `reset(seed=...)` replays the same episode. The step reward is the environment's `reward`; `info` has the breakdown and, at the end, `final_score`.

```python
import gymnasium as gym
import apm_env.gym_env  # registers apm_env/ProjectManager-v0

env = gym.make("apm_env/ProjectManager-v0", task_id=["easy", "generated_easy"])
obs, info = env.reset(seed=0)
masks = env.unwrapped.action_masks()
```

`apm_env.gym_env.make_vec_env(n, scenario, split)` builds `n` copies behind a `gymnasium.vector` env (`async_=True` for one process each) and `vec_action_masks(vec)` stacks their masks. `render_mode="ansi"` makes `render()` return the text view of the state (`apm_env/render.py`'s `render_text(observation)` gives it for any observation). `uv run python scripts/play.py --scenario easy --policy heuristic` prints that view as a policy plays, and `scripts/benchmark_speed.py` measures steps per second.

[examples/train_ppo.py](examples/README.md) trains sb3-contrib's MaskablePPO on it (`uv sync --extra rl-train`, which pulls in PyTorch), evaluating against the heuristic and random policies as it goes. [examples/grpo_train.py](examples/README.md) is a sketch of fine-tuning an LLM with TRL's GRPO, rewarding each day's action JSON with the final score of the episode it leads to; it needs a GPU and has not been run yet (its reward function is tested).

### Run Locally (No Docker)

```python
from apm_env import AdaptiveProjectManagerEnv, Assignment, ProjectAction

env = AdaptiveProjectManagerEnv()
obs = env.reset(task_id="easy")

while not obs.done:
    action = ProjectAction(
        assignments=[Assignment(employee_id="emp_1", task_id="task_1")], contingency_action="none"
    )
    obs = env.step(action)
    print(
        f"Day {obs.day}: {obs.project_completion:.0%} complete, burnout={obs.average_burnout:.2f}"
    )
```

### Run the Server Locally

```bash
uv run server                                     # console script -> apm_env.server.app:main (0.0.0.0:8000)
uv run server --host 127.0.0.1 --port 8001        # --host / --port; `uv run server --help`
uv run uvicorn apm_env.server.app:app --port 8000 # same app, run by uvicorn directly (e.g. --workers)
```

**Concurrent sessions.** Each WebSocket session (one per `AdaptiveProjectManagerClient`) gets its own environment instance, and instances share no state. The server accepts one session at a time by default; set `APM_MAX_CONCURRENT_ENVS` to allow more (a whole number, at least 1; anything else stops the server at startup). A connection beyond the limit gets a `CAPACITY_REACHED` error.

```bash
APM_MAX_CONCURRENT_ENVS=8 uv run server
docker run -p 8000:8000 -e APM_MAX_CONCURRENT_ENVS=8 adaptive-project-manager:latest
```

**Logging.** The server writes one key=value line to stderr per reset and per step, with the request id and the episode id (and only scalars such as day, reward, done and final score; the action is logged at DEBUG, observations never). Every HTTP request and WebSocket connection gets a request id: the client's `X-Request-ID` header if it is a plain token of up to 128 characters, otherwise a new one; HTTP responses echo it in `X-Request-ID`. All resets and steps of one WebSocket connection share its request id. Set the level with `APM_LOG_LEVEL` (`DEBUG`, `INFO` (default), `WARNING`, ...; an unknown name stops the server at startup).

```text
ts=2026-12-03T10:15:02.114+00:00 level=INFO logger=apm_env.server.environment event=reset request_id=4bec555e8d744326abfa88ecba75af0e episode_id=da4466d3-d9d6-4ea9-8aeb-1626e881ab1d task_id=hard total_days=22 tasks=15 employees=5
ts=2026-12-03T10:15:02.120+00:00 level=INFO logger=apm_env.server.environment event=step request_id=4bec555e8d744326abfa88ecba75af0e episode_id=da4466d3-d9d6-4ea9-8aeb-1626e881ab1d step=1 day=1 reward=-0.00625 done=False final_score=-
```

### Dashboard (Mission Control)

With the server running, open `http://localhost:8000/web/` and pick the **Custom** tab. There is one dashboard, the Gradio UI in `apm_env/server/custom_gradio_ui.py` (`GET /dashboard` redirects to it). It plays real multi-step episodes: OpenEnv's web interface keeps one environment for the page, so reset and step share an episode, which plain HTTP `POST /step` cannot do. (An earlier static page at `/dashboard` was removed: it called `/reset` and `/step` over HTTP, where every request builds a fresh environment, so it could not play a whole episode.)

The scenario list has all seven shipped scenarios and the generated presets (`generated_easy` ... `generated_expert`); a seed field appears for the generated ones. Before a reset the panels show the scenario's real first observation.

- **Task timeline.** A Gantt chart of the days played so far: one bar per task and day, showing progress, completion, waiting on dependencies or no work (each state has its own fill pattern and label, not just a colour), with deadline markers. Observations carry no history, so the dashboard records a per-day snapshot of every task in its session history.
- **Replay viewer.** Open the *Replay viewer* section, upload a trajectory written by `evaluate.py --trajectories` or `inference.py --trajectories` (schema: [docs/TRAJECTORIES.md](docs/TRAJECTORIES.md)) or pick one the server finds under `outputs/` (set `APM_TRAJECTORY_DIR` to look elsewhere), and move the step slider: each step shows the text rendering of the observation, the action taken and its reward breakdown; the last frame is the final state. A file that is not a trajectory is reported as an error instead of crashing the page.
- **Dependency graph.** Tasks laid out left to right by dependency depth, with arrows from a task to the tasks that need it. The critical path (the chain with the most estimated effort, a thick amber line and `CRITICAL` in the node labels) is computed from the observation; the node labels also carry the status as a word. It needs no extra dependency (plotly is already used by the dashboard).
- **Manual play.** Play a scenario yourself: assignments (a table, or *Auto assign*), a contingency action, priority escalation and *Rest* (employees to give the day off). Controls for the optional mechanics appear only in scenarios that enable them: *Mitigate risks* (`risk_mitigation`), *Release the contractor* (`contractor_release`) and *Cut scope* (`scope_negotiation`; it lists only the tasks the environment allows cutting). None of the seven shipped scenarios enables them yet, so they show up in custom scenarios. When the episode ends, a score panel lists the grader's components (completion, deadline, budget, team health, stakeholder satisfaction, each with weight, score and points), the quality score and escaped bugs (with `quality_tracking`), any scenario-grader adjustment, whether a failure settled the remaining days, the terminal reward and the episode return.
- **Accessibility and phones.** Text contrast meets WCAG AA, status is shown in words and shapes as well as colour, every control is labelled, and the layout stacks at about 380px. What was checked and what still needs a manual look: [docs/ACCESSIBILITY.md](docs/ACCESSIBILITY.md).

### Docker

```bash
docker build -t adaptive-project-manager:latest .
docker run -p 8000:8000 adaptive-project-manager:latest
```

The base image is pinned (`ARG BASE_IMAGE` in the `Dockerfile`). `openenv-base` has no version tags, only `latest` and a `sha-<commit>` tag per OpenEnv build, so the pin is a `sha-*` tag; the Dockerfile comment says how to bump it, and `--build-arg BASE_IMAGE=<image>` overrides it for one build.

### Deploy

```bash
openenv push --repo-id your-username/adaptive-project-manager
```

Releases deploy the project's own Space automatically (see [Releasing](#releasing)).

---

## Testing

```bash
uv sync --extra dev  # installs pytest, hypothesis, ruff and mypy
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run mypy          # strict for the simulation package, lenient for the UI and inference.py
uvx pre-commit install  # optional: run ruff and whitespace checks on every commit
uv run --extra docs mkdocs build --strict   # the documentation site; docs/API.md is generated (scripts/gen_api_docs.py)
```

Optional extras: `rl` (Gymnasium wrapper; its tests skip without it), `rl-train`, `llm-train` (the examples), `docs` (mkdocs). CONTRIBUTING.md has the full list of checks.

The wheel is checked separately (CI: `.github/workflows/package.yml`): build it, install it into a clean virtual environment and run `scripts/wheel_smoke.py` from outside the checkout, so nothing is imported from the source tree:

```bash
uv build
uv venv /tmp/apm-wheel --python 3.12 && uv pip install --python /tmp/apm-wheel/bin/python dist/*.whl
(cd /tmp && /tmp/apm-wheel/bin/python -I "$OLDPWD/scripts/wheel_smoke.py")
```

The Docker image is checked the same way (CI: `.github/workflows/docker.yml`): build it, start a container and run `scripts/server_smoke.py` against it (`/health`, `/tasks`, `/version`, `/dashboard`'s redirect, `POST /reset`, the `409` for a session-less `POST /step`, and one full episode over the WebSocket), then check that the container runs as uid 1000 and its `HEALTHCHECK` turns healthy. The script works against any running server, `uv run server` included:

```bash
docker build -t adaptive-project-manager:latest . && docker run -d -p 8000:8000 adaptive-project-manager:latest
uv run python scripts/server_smoke.py http://localhost:8000
```

`tests/test_dockerfile.py` checks the Dockerfile and `.dockerignore` statically (pinned base image and uv, non-root user, health check, what the build context keeps and leaves out), so those run without Docker.

`tests/test_golden.py` replays a fixed action script per scenario and compares every step reward and the final state and score with `tests/golden/*.json`, so any change to the simulation or scoring fails until it is announced. After an intended change, run `python scripts/regen_golden.py` to see what moved, then `python scripts/regen_golden.py --write` to update the files (nothing is written without `--write`), and say so in the commit. Property-based tests (`tests/test_properties.py`, hypothesis) check bounds, the reward breakdown and determinism on random action sequences.

All graders verified for bound compliance: scores always in [0.0, 1.0]. Deterministic seeds ensure reproducible results across runs.

> Full test results and performance data: [docs/RESULTS.md](docs/RESULTS.md)

---

## Versioning

Releases follow [Semantic Versioning](https://semver.org/) for the package, with what counts as the public interface spelled out for a benchmark:

- **Major** (`X`): a breaking change to the interface: removing or renaming an action, observation field, `task_id`, endpoint or public import; changing their meaning in a way that breaks clients.
- **Minor** (`Y`): anything backwards compatible that adds to it (new scenarios, actions, observation fields, endpoints), and **any change to `SCORING_VERSION`**.
- **Patch** (`Z`): fixes, documentation and packaging that change neither the interface nor scores.

`SCORING_VERSION` (`apm_env/graders/version.py`, see [Scoring Version](#scoring-version)) is versioned separately and only goes up when step rewards or final scores change. A release that bumps it is at least a minor release and says so in [CHANGELOG.md](CHANGELOG.md); scores are only comparable within one scoring version, so quote both versions (`GET /version` reports them) next to a published result. Until 1.0.0, minor releases may also contain breaking changes, flagged in the changelog.

## Releasing

The package version comes from git tags (setuptools-scm): the commit tagged `vX.Y.Z` builds version `X.Y.Z`, and any other commit builds a dev version such as `0.2.1.dev3+g1a2b3c4` (`0.1.devN+g...` before the first tag), so `uv build` works without a tag. `GET /version` reports the installed version. A Docker build has no `.git`, so the image gets its version from the `APM_VERSION` build argument (`docker build --build-arg APM_VERSION=1.2.3 .`) and reports `0.0.0+unknown` without it.

To release: in [CHANGELOG.md](CHANGELOG.md), rename `[Unreleased]` to `[X.Y.Z] - YYYY-MM-DD` and start a new empty `[Unreleased]` section, commit, then tag that commit and push the tag:

```bash
git tag -a v0.2.0 -m "v0.2.0"
git push origin v0.2.0
```

The tag starts these workflows:

- `.github/workflows/release.yml` creates the GitHub release with that version's CHANGELOG section as the notes (`python scripts/changelog_section.py v0.2.0` prints them; it fails if the section is missing or empty). Versions such as `0.2.0rc1` become pre-releases.
- `.github/workflows/publish.yml` builds the sdist and wheel, checks that they carry exactly the tag's version, smoke-tests the wheel and publishes it to PyPI with [trusted publishing](https://docs.pypi.org/trusted-publishers/) (no API token).
- `.github/workflows/deploy-space.yml` deploys the tagged checkout to the Hugging Face Space with `scripts/deploy_space.py`: one commit with every file not listed in `.hfignore`, deleting Space files that are no longer part of it (`.gitattributes` is kept), after setting the Space variable `APM_VERSION` to the release version (Spaces pass variables to the Docker build, so `/version` reports it). `python scripts/deploy_space.py --version 0.2.0 --dry-run` lists what would be uploaded; the script refuses to upload files git doesn't track.

One-time maintainer setup:

- **PyPI trusted publisher.** On PyPI, add a trusted publisher for the project `openenv-adaptive-project-manager` (for the first release, a "pending" publisher under your account's Publishing settings): owner `VirusHacks`, repository `AdaptiveProjectManagerEnv`, workflow `publish.yml`, environment `pypi`.
- **GitHub environment `pypi`.** Create it under Settings > Environments, ideally with required reviewers and a deployment rule limited to `v*` tags, so a pushed tag waits for approval before anything is uploaded.
- **Hugging Face token.** Add the repository (or `huggingface` environment) secret `HF_TOKEN`: a Hugging Face token with write access to the Space. The deploy workflow runs in the GitHub environment `huggingface`, which can be protected the same way.
- **Space id (optional).** The repository variable `HF_SPACE_ID` (Settings > Secrets and variables > Actions > Variables) selects the Space; without it the workflow deploys to `virustechhacks/adaptive-project-management`.

---

## Project Structure

```
├── apm_env/                         # The installable package (everything the wheel ships)
│   ├── __init__.py                  # Re-exports the env, client and models
│   ├── models.py                    # Pydantic models (Action, Observation, State)
│   ├── client.py                    # HTTP/WebSocket environment client
│   ├── names.py                     # Distribution, import, env and image names (see Names)
│   ├── trajectories.py              # JSONL episode logs (docs/TRAJECTORIES.md)
│   ├── gym_env.py                   # Gymnasium wrapper, action masks, vectorized helper (`rl` extra)
│   ├── render.py                    # ASCII rendering of an observation (render_text)
│   ├── server/
│   │   ├── app.py                   # FastAPI application (`apm_env.server.app:app`)
│   │   ├── info.py                  # GET /tasks and GET /version
│   │   ├── structured_log.py        # key=value logging, request ids (APM_LOG_LEVEL)
│   │   ├── environment.py           # Environment class: constants, reset() and step() orchestration
│   │   ├── engine/                  # Simulation mechanics, one mixin per concern
│   │   │   ├── assignments.py       #   Assignments and reprioritization
│   │   │   ├── base.py              #   Shared state for the mixins
│   │   │   ├── work.py              #   Work progress, productivity, technical debt
│   │   │   ├── task_status.py       #   Dependencies, blocked status, deadlines
│   │   │   ├── burnout.py           #   Burnout accumulation and recovery
│   │   │   ├── budget.py            #   Daily running costs
│   │   │   ├── events.py            #   Scheduled events and employee availability
│   │   │   ├── contingency.py       #   Contingency actions
│   │   │   ├── scope.py             #   Scope negotiation (optional)
│   │   │   ├── quality.py           #   Work quality and escaped bugs (optional)
│   │   │   ├── rewards.py           #   Shaped step reward
│   │   │   ├── stakeholders.py      #   Stakeholder satisfaction
│   │   │   ├── termination.py       #   End-of-episode checks
│   │   │   └── observation.py       #   Observation building
│   │   ├── custom_gradio_ui.py      # Mission Control dashboard (Gradio, the one UI)
│   │   └── ui_core.py               # Dashboard logic without Gradio (scenarios, session manager)
│   ├── tasks/
│   │   ├── scenarios/               # Scenario definitions as YAML data
│   │   │   ├── easy.yaml            #   Small Web Launch scenario (seed 42)
│   │   │   ├── medium.yaml          #   Startup MVP Crunch scenario (seed 1337)
│   │   │   ├── hard.yaml            #   Enterprise Migration Crisis scenario (seed 9001)
│   │   │   ├── mobile_app_launch.yaml  # Mobile App Launch (seed 2024)
│   │   │   ├── data_platform_migration.yaml  # Data Platform Migration (seed 7331)
│   │   │   ├── security_incident_response.yaml  # Security Incident Response (seed 4040)
│   │   │   └── open_source_release.yaml  # Open-Source 1.0 Release (seed 1010)
│   │   ├── loader.py                # Loads and validates scenario files
│   │   ├── generator.py             # Procedural scenarios from a seed (generated_*)
│   │   ├── splits.py                # Disjoint train/test seeds for generated scenarios
│   │   ├── curriculum.py            # CURRICULUM: scenarios and presets in stages, easy to expert
│   │   ├── easy.py, medium.py, hard.py  # get_*_task(): load the matching scenario file
│   │   ├── sim_config.py            # SimConfig: tuning constants, overridable per scenario
│   │   ├── risks.py                 # How scheduled events link to risks
│   │   ├── skills.py                # Skill matching and related skills
│   │   └── validation.py            # Scenario validation
│   ├── policies/                    # Rule-based policies: Policy interface (reset/act)
│   │   ├── base.py                  #   Policy, the interface to implement
│   │   ├── rollout.py               #   run_episode(policy, task_id)
│   │   ├── heuristic.py             #   HeuristicPolicy, the baseline (inference.py's fallback)
│   │   ├── random_policy.py         #   RandomPolicy (seeded)
│   │   └── idle.py                  #   IdlePolicy (never acts)
│   ├── solvers/                     # Planners that search the real environment
│   │   └── beam.py                  #   Beam search: completing plans, best known scores
│   └── graders/
│       ├── base_grader.py           # Shared multi-dimensional scoring
│       ├── easy_grader.py           # Easy task grader
│       ├── medium_grader.py         # Medium task grader (event-aware)
│       ├── hard_grader.py           # Hard task grader (crisis-aware)
│       └── version.py               # SCORING_VERSION and its history
├── server/app.py                    # Shim: re-exports apm_env.server.app (`openenv validate` looks here)
├── models.py, client.py             # Shims: re-export apm_env.models / apm_env.client for old imports
├── inference.py                     # LLM baseline inference script
├── openenv.yaml                     # OpenEnv spec configuration
├── pyproject.toml                   # Dependencies (uv-managed)
├── Dockerfile                       # Container definition
├── mkdocs.yml                       # Documentation site (docs/, built with the `docs` extra)
├── CONTRIBUTING.md, CODE_OF_CONDUCT.md, SECURITY.md, CHANGELOG.md
├── examples/                        # first_policy.ipynb tutorial, RL training examples (examples/README.md)
├── scripts/
│   ├── local_verify.py              # Checks scenario configs and inference log format
│   ├── quick_test.py                # Smoke-tests one episode against the Docker image
│   ├── debug_score.py               # Traces episode termination and final score (Docker)
│   ├── play.py                      # Watch a policy play as text (ASCII rendering)
│   ├── benchmark_speed.py           # Simulation steps per second
│   ├── gen_api_docs.py              # Generates docs/API.md from the models and the app
│   ├── reward_distribution.py       # Measures raw step rewards over many rollouts
│   ├── evaluate.py                  # Policies x scenarios x seeds -> JSON/CSV results and a summary
│   ├── llm_eval.py                  # Shared in-process harness for LLM runs (ablation, benchmark)
│   ├── prompt_ablation.py           # Prompt variants x scenarios with an LLM (--dry-run without one)
│   ├── benchmark.py                 # Models + built-in policies x scenarios -> docs/LEADERBOARD.md
│   ├── benchmark.example.yaml       # Example model list for benchmark.py
│   ├── solve.py                     # Beam-search planner on every scenario -> docs/best_known_scores.json
│   ├── regen_golden.py              # Checks or (with --write) regenerates tests/golden/
│   ├── wheel_smoke.py               # Smoke-tests an installed wheel (reset/step, server app)
│   ├── server_smoke.py              # Smoke-tests a running server, e.g. the Docker image (HTTP + WebSocket)
│   ├── changelog_section.py         # Prints a version's CHANGELOG.md section (release notes)
│   ├── deploy_space.py              # Deploys the checkout to the Hugging Face Space (release workflow)
│   └── validate_deployment.sh/.ps1  # Checks the HF Space, Docker build and `openenv validate`
├── tests/                           # pytest suite (`uv run pytest`)
├── docs/                            # The documentation site (mkdocs.yml has the navigation)
│   ├── index.md, first_policy.md    #   Landing page, tutorial pointer
│   ├── Problem.md, Architecture.md, Tasks.md, State_Actions.md, Reward_Design.md  # Design documents
│   ├── API.md                       #   Generated by scripts/gen_api_docs.py
│   ├── LEADERBOARD.md               #   Generated by scripts/benchmark.py (rows in leaderboard.json)
│   ├── best_known_scores.json       #   Written by scripts/solve.py
│   ├── RESULTS.md                   #   Historical test report (April 2026) plus current baselines
│   ├── TRAJECTORIES.md              #   JSONL trajectory format (--trajectories)
│   └── ACCESSIBILITY.md             #   Dashboard accessibility checks
└── .github/                         # Workflows, issue and PR templates, Dependabot, CODEOWNERS
```

The code is one package, `apm_env`; import from it (`from apm_env import AdaptiveProjectManagerEnv, ProjectAction`). The top-level `models.py`, `client.py` and `server/app.py` are thin re-exports kept for older imports and for OpenEnv's tooling; they are not part of the wheel.

### Names

The project has one name per context (defined in `apm_env/names.py`; `tests/test_names.py` keeps the files below in line with it):

| Context | Name | Where |
|---------|------|-------|
| Distribution (`pip install`, PyPI, `importlib.metadata`) | `openenv-adaptive-project-manager` | `pyproject.toml` `[project].name` |
| Import package | `apm_env` | `from apm_env import ...` |
| Environment (OpenEnv) and Docker image | `adaptive-project-manager` | `openenv.yaml` `name`, `create_app(env_name=...)`, `docker build -t adaptive-project-manager:latest`, `LOCAL_IMAGE_NAME` in `.env.example`, `openenv push --repo-id <user>/adaptive-project-manager` |
| Source repository | `AdaptiveProjectManagerEnv` | GitHub |
| Hosted Space | `virustechhacks/adaptive-project-management` | The live Hugging Face Space; its URL predates this scheme and is kept as deployed |

---

## OpenEnv Interface

The environment implements the standard OpenEnv server interface, so any OpenEnv client or training loop can drive it.

| Endpoint / method | Behaviour |
|-------------------|-----------|
| `reset(task_id, seed)` | Returns the initial observation for a scenario (`easy`, `medium`, `hard`, ...; `GET /tasks` lists them); each fixed scenario has its own seed and ignores `seed`, a generated one (`generated`, `generated_easy`, ...) is generated from `seed` |
| `step(action)` | Advances one project day and returns observation, reward and `done`; the final observation carries `final_score` |
| `state()` | Returns the episode id and step count |
| HTTP / WebSocket | Served by FastAPI (`apm_env/server/app.py`) and packaged with the provided Dockerfile |
| Hosted instance | [Hugging Face Space](https://huggingface.co/spaces/virustechhacks/adaptive-project-management) |

---

## Documentation Map

The documents below are also published as one site (`mkdocs.yml`; build it with `uv run --extra docs mkdocs serve`).

| Document | Contents |
|----------|----------|
| [examples/first_policy.ipynb](examples/first_policy.ipynb) | Tutorial: write a small policy and score it against the baselines |
| [docs/Problem.md](docs/Problem.md) | Why project management is a sequential decision problem, why RL is a good fit, and why fixed rules fail |
| [docs/Architecture.md](docs/Architecture.md) | System design, component interactions, runtime flow, determinism guarantees |
| [docs/Reward_Design.md](docs/Reward_Design.md) | Reward function derivation, weight rationale, anti-exploit defenses, discount factor analysis |
| [docs/State_Actions.md](docs/State_Actions.md) | Observation and action space design, long-running task model, productivity formula, contingency action semantics |
| [docs/Tasks.md](docs/Tasks.md) | Task specifications, team compositions, dependency graphs, scheduled events, expected performance ranges |
| [docs/API.md](docs/API.md) | Generated field tables for the models, the HTTP endpoints and the `Policy` interface |
| [docs/LEADERBOARD.md](docs/LEADERBOARD.md) | Benchmarked models and the built-in policies |
| [docs/RESULTS.md](docs/RESULTS.md) | Historical test report (April 2026, scoring version 1) plus current baselines in section 9.0 |
| [docs/TRAJECTORIES.md](docs/TRAJECTORIES.md), [docs/ACCESSIBILITY.md](docs/ACCESSIBILITY.md) | Trajectory log format; dashboard accessibility checks |
| [CHANGELOG.md](CHANGELOG.md) | Changes per release, including every `SCORING_VERSION` change |

---

## Research Questions

The environment is designed to support questions such as:

1. **Long-horizon credit assignment.** Can an agent learn that overtime on day 3 causes a productivity collapse on day 15, when the reward for the extra throughput arrives immediately?
2. **Planning under disruption.** How well do policies recover when key staff become unavailable or scope grows mid-project, and does anticipating scheduled risk help?
3. **Multi-objective trade-offs.** How do agents balance delivery, budget, team health and stakeholder satisfaction, and do they over-optimize any single component of the grader?
4. **LLM agents versus learned policies.** Where do zero-shot language-model agents fall short of policies trained with reinforcement learning, and does structured state (dependency graphs, critical path) narrow the gap?
5. **Reward-shaping robustness.** Do dense step rewards align with the terminal score, or can agents exploit the shaping?

---

## Limitations

- **Fixed scenarios.** The hand-authored scenarios have fixed seeds and ignore the `seed` argument to `reset` (passing one emits a `UserWarning`); only the [generated scenarios](#generated-scenarios) vary with it. Generated projects are built from a small vocabulary of skills, task kinds and disruption types, so they vary in structure more than in story.
- **Deterministic disruptions.** In the shipped scenarios every risk fires on its scheduled day. The optional `stochastic_risks` mechanic uses each risk's probability, but its draws come from the scenario's own seed, so for a fixed scenario they are the same in every episode.
- **Scoring changes.** Reward and grader fixes change scores, so results are only comparable within one `scoring_version` (see [Scoring Version](#scoring-version)); scores published before versioning used the implicit version 1.
- **Reward shaping gaps.** Known weaknesses of the step reward, such as the lack of a penalty for idle capacity, are listed under [Known Gaps](docs/Reward_Design.md#known-gaps) in `docs/Reward_Design.md`. None of them affects the final score.
- **Baselines.** The built-in policies' scores are reproducible (`scripts/evaluate.py`); no LLM has been benchmarked under the current scoring (see [Baseline Scores](#baseline-scores)), and the strong-agent targets are targets, not measurements.

---

## Contributing

New to reinforcement learning or open source? Start with [`examples/first_policy.ipynb`](examples/first_policy.ipynb), browse the [Roadmap](ROADMAP.md) or open [`good first issue`](https://github.com/VirusHacks/AdaptiveProjectManagerEnv/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) tickets, and comment `/take` on an unassigned issue to claim it before opening a pull request.

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, local checks (`make test`, `make lint`, `make typecheck`), golden-trajectory and exploit-test rules, and what counts as a scoring change. See [MAINTAINERS.md](MAINTAINERS.md) for governance and review areas, and use [GitHub Discussions](https://github.com/VirusHacks/AdaptiveProjectManagerEnv/discussions) for questions or sharing RL experiments. Please follow the [Code of Conduct](CODE_OF_CONDUCT.md); report security problems privately as described in [SECURITY.md](SECURITY.md).

---

## License

Released under the [BSD 3-Clause License](LICENSE). The project skeleton was generated with the [OpenEnv](https://github.com/meta-pytorch/OpenEnv) environment template; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

---

## Citation

If you use this environment in your research, please cite:

```bibtex
@software{adaptive_project_manager_env,
  title  = {Adaptive Project Manager Environment: A Reinforcement Learning Benchmark for Software Project Management under Uncertainty},
  author = {{VirusHacks}},
  year   = {2026},
  url    = {https://github.com/VirusHacks/AdaptiveProjectManagerEnv}
}
```

---

<div align="center">

[Problem](docs/Problem.md) · [Architecture](docs/Architecture.md) · [Rewards](docs/Reward_Design.md) · [Tasks](docs/Tasks.md) · [Results](docs/RESULTS.md) · [Leaderboard](docs/LEADERBOARD.md)

</div>
