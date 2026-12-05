# Reward Design for `AdaptiveProjectManagerEnv`

This document defines the reward function used in `AdaptiveProjectManagerEnv`, explains why each term exists, and shows how the design reduces reward hacking.

The code is the source of truth: the step reward is `_calculate_reward` and `_scale_reward` in `apm_env/server/environment.py`, and the final score is `apm_env/graders/`. Every formula and constant below is taken from there. Results are only comparable within one `SCORING_VERSION` (`apm_env/graders/version.py`, reported in every observation).

## At a Glance

- **Design goal:** reward strong project-management behavior, not just task completion.
- **Structure:** a dense, bounded step reward every day, plus a final score in $[0,1]$ when the episode ends. The environment reports them separately.
- **Core tension modeled:** speed, budget, team health, and delivery quality.
- **Primary safeguards:** completion rewards follow the scenario's own priorities, assignment bonuses count once, reassignment and burnout cost reward, and the final score checks the outcomes that step rewards can't.
- **Long-horizon focus:** delayed effects (burnout, technical debt, scheduled events) plus the terminal score reward planning ahead.

## Why Reward Design Matters

The reward function is the most important part of this environment.

The environment is only useful if the agent learns behavior that resembles a good project manager.

A poorly designed reward can produce an agent that appears successful according to the score, while behaving in unrealistic or undesirable ways.

For example, an agent might:

- repeatedly switch employees between tasks,
- complete only easy tasks,
- ignore critical blockers,
- overwork the team,
- intentionally sacrifice long-term success to maximize short-term reward.

This failure mode is called **reward hacking**.

So the reward should not only encourage progress; it should encourage the **right** progress.

---

## Reward Design Goals

The reward function is designed to encourage five properties:

1. Deliver the project successfully.
2. Prioritize critical-path work.
3. Respect deadlines and budget.
4. Avoid employee burnout.
5. Make decisions with long-term consequences in mind.

These goals are intentionally aligned with the final grader.

If the step reward encourages one behavior but the final grader rewards something else, the agent may learn the wrong strategy.

---

## Overall Reward Structure

The environment produces two signals:

- every `step()` returns a **step reward** $R_t$ (the observation's `reward`), with its unscaled value $R^{\text{raw}}_t$ (`raw_reward`) and a per-component breakdown (`reward_breakdown`);
- the final observation also carries the **final score** $F \in [0, 1]$ (`final_score`).

The final step's reward also pays a **terminal reward** of $20F$ (see [Terminal Reward](#terminal-reward)), so the undiscounted return $\sum_t R_t$ already combines the dense shaping with the outcome:

$$
\sum_{t=0}^{T-1} R_t = \sum_{t=0}^{T-1} D_t + 20F
$$

where $D_t$ is the dense (clipped) part of each step's reward and $T$ is the episode length. For reference, the heuristic policy collects a dense return $\sum_t D_t$ of 0.89 / 1.70 / 2.31 and a final score of 0.89 / 0.63 / 0.42 on easy / medium / hard (the golden trajectories in `tests/golden/`), so its return is 18.8 / 14.3 / 10.8.

Dense rewards help the agent learn which daily decisions are good; the final score decides whether the overall project outcome is actually good. Using both avoids two common failures:

| Failure        | Cause                                                                  |
| -------------- | ---------------------------------------------------------------------- |
| Sparse reward  | Agent receives reward only at the end and cannot learn                 |
| Reward hacking | Agent optimizes small local rewards without caring about final success |

---

## Step Reward Formula

Each step simulates one working day. The reward is computed after the day's work, burnout and budget updates:

$$
R^{\text{raw}}_t = \underbrace{R_{\text{progress}} + R_{\text{efficiency}} - P_{\text{delay}} - P_{\text{burnout}} - P_{\text{reassign}}}_{D^{\text{raw}}_t} + R^{\text{term}}_t
$$

$$
R_t = \underbrace{\operatorname{clip}\left(\frac{D^{\text{raw}}_t}{40}, -1, 1\right)}_{D_t} + \frac{R^{\text{term}}_t}{40}, \qquad R^{\text{term}}_t = \begin{cases} 800\,F & \text{on the final step} \\ 0 & \text{otherwise} \end{cases}
$$

where:

- $R_{\text{progress}}$ rewards meaningful project progress.
- $R_{\text{efficiency}}$ rewards good resource allocation.
- $P_{\text{delay}}$ penalizes the passing of time and missed deadlines.
- $P_{\text{burnout}}$ penalizes unhealthy team behavior.
- $P_{\text{reassign}}$ penalizes pulling people off unfinished work.

`reward_breakdown` reports nine components that sum to $R^{\text{raw}}_t$ (penalties negative): `completion`, `unblock` and `critical_path_bonus` make up $R_{\text{progress}}$; `skill_match` is $R_{\text{efficiency}}$; `time_cost` and `overdue` are $P_{\text{delay}}$; `burnout` and `reassignment` are the last two penalties; `terminal_score` is $R^{\text{term}}_t$. Every step's reward is in $[-1, 1]$ except the final one, which is in $[-1, 21]$.

### Scaling

The divisor of 40 comes from measuring $R^{\text{raw}}$ over heuristic, idle and random rollouts of every scenario (`python scripts/reward_distribution.py`, 6,810 steps). It ranged from -6.5 to +35.6. The earlier divisor of 10 saturated 5% of all steps and 15% of the heuristic's, exactly the large completions that unblock the most work, so they all looked alike. With 40, no measured step reaches the clip. The scaling is linear, so the return stays proportional to the sum of raw rewards (a squashing function such as tanh would make splitting completions across days pay); the clip only bounds states no measured rollout reached.

### Terminal Reward

The dense components are shaping: they pay for things that usually lead to a good project, but they don't add up to the grader's verdict. The exploit suite (`tests/test_exploit_policies.py`) found policies that collect more dense reward while scoring lower. On hard, the heuristic plus escalating every task earned a dense return of 1.61 against the heuristic's 1.43 while scoring 0.12 against 0.24 (it finished blockers earlier, which pays more `critical_path_bonus`, and let the production hotfix lapse, which costs the grader 0.08 but the dense reward only -3 a day). With the burnout-aware heuristic, overtime every day and emergency funding every day still earned more dense return than it while scoring 0.02 lower. An RL agent maximizing the return would learn those exploits.

So the final step pays $R^{\text{term}} = 800F$ in raw units (`SimConfig.reward_terminal_score`), $20F$ after scaling. The weight was chosen from measurements (every pair of episodes over the heuristic, the exploit policies and 150 random-policy episodes per scenario that differ in score by at least 0.005, 31,908 pairs):

| Scaled weight $W$ | Pairs where the lower-scoring episode has the higher return | Largest score gap inverted |
| ---- | ---- | ---- |
| 0 (dense only) | 15.8% | 0.231 |
| 5 | 7.0% | 0.197 |
| 10 | 2.8% | 0.183 |
| 20 | 1.4% | 0.078 |
| 40 | 0.5% | 0.038 |

The exploits need $W > 6$; $W = 20$ beats them by more than 3x and makes any score gap above 0.08 decide the return, while the dense part (a return of about -1 to +2.5) still matters within a few hundredths of score, which is what shaping is for. The terminal part is scaled by the same 40 but not clipped: clipping it would flatten exactly the differences it exists to show. `tests/test_reward_scale.py` checks that across the heuristic, idle and 30 random-policy episodes per scenario, an episode scoring 0.1 more always earns a higher return.

### Notation Summary

- $t$: current day index.
- $i$: employee index.
- $T$: episode length in days (at most the scenario's `total_days`).
- $\gamma$: discount factor (training choice).
- $F$: final score; $20F$ is paid with the final step's reward.

All coefficients are class constants on `AdaptiveProjectManagerEnv`, whose defaults come from `SimConfig` (`apm_env/tasks/sim_config.py`). The shipped scenarios all use the defaults; a scenario may override them with a `sim_config` mapping.

---

## Progress Reward

The project should reward the completion of meaningful work.

However, not all tasks are equally important.

Tasks on the critical path receive larger rewards because they determine whether the project can finish on time.

We define:

$$
R_{\text{progress}} = 5C_{\text{critical}} + 2C_{\text{normal}} + U + 1.5\sum_{k \in \text{completed}} D_k
$$

where:

- $C_{\text{critical}}$ = number of tasks completed today that the scenario put on the critical path or gave `critical` priority (`original_is_critical_path` or `original_priority`). Escalating a task doesn't make it worth more.
- $C_{\text{normal}}$ = number of other tasks completed today (including bugs spawned by technical debt).
- $U$ = number of tasks that went from `blocked` to `todo` today because their last dependency finished (or a cancelled buy-vs-build alternative was removed from their dependencies).
- $D_k$ = the critical-path bonus count for completed task $k$: the unresolved tasks that depend on it, directly or transitively.

Reward events (raw):

| Event                                  | Reward             |
| -------------------------------------- | ------------------ |
| Complete critical-path/critical task   | +5                 |
| Complete ordinary task                 | +2                 |
| Unblock another task                   | +1 per task        |
| Critical-path bonus                    | +1.5 per downstream task |

A direct dependent that becomes workable earns both its +1 unblock and its +1.5 share of the bonus.

Why these weights?

- Critical-path tasks matter more because delaying them delays the entire project.
- Ordinary tasks still matter, but should not dominate the reward.
- Unblocking work, especially deep blockers, is valuable because it creates future options. On the hard scenario, finishing `task_1` (12 downstream tasks) is worth 5 + 2 + 18 = 25 raw, before the skill bonus and time cost.

---

## Efficiency Reward

The environment should reward assigning the right people to the right work.

$$
R_{\text{efficiency}} = 0.5\, M
$$

where $M$ is the number of employees whose **accepted** assignment today puts them on a new task (or gives an idle employee work) whose `required_skill` is one of their skills (an exact match).

| Assignment Type                             | Reward |
| ------------------------------------------- | ------ |
| Accepted, exact skill match, new task       | +0.5   |
| Accepted, employee's current task (restated) | 0     |
| Accepted, partial or no match               | 0      |
| Rejected (unknown, unavailable, blocked, finished task, ...) | 0 |

Each employee counts at most once per step: listing the same assignment several times adds nothing, and if an employee is listed on several tasks only the last accepted one takes effect and counts. The bonus rewards new allocation only: an assignment that keeps an employee on the task they were already working on at the start of the day is accepted but earns nothing, so re-sending standing assignments every day is worth exactly as much as sending only changes. Skill match also drives productivity (exact 1.0, partial 0.5, none 0.0), which is where partial matches pay off. In a scenario that gives employees proficiency levels (`skill_levels`), productivity and technical-debt quality use the level-scaled match, but the bonus still only asks whether the employee has the exact skill: it rewards allocating by skill, and the level shows up in the work done.

The reward is intentionally small. If it were large, the agent could farm it instead of delivering work (see [Risk 2](#risk-2-constant-reassignment)).

---

## Delay Penalty

The environment should discourage stalling and missed deadlines.

$$
P_{\text{delay}} = 0.25 + 3O
$$

where:

- 0.25 is a flat cost for every step (every day that passes).
- $O$ = number of critical-path tasks that are overdue: unresolved after their `deadline_day` (`day > deadline_day`). A critical-path task without a `deadline_day` uses the project deadline (`total_days`), which no episode runs past, so in practice only explicit deadlines trigger it; in the shipped scenarios that is the hard scenario's production hotfix (`task_16`, due day 10). The same rule drives the observation's `overdue_tasks`. The check uses the task's current critical flag, so a task the agent escalated can be penalized too (escalation can cost reward, never earn it).

| Event                                     | Raw penalty |
| ----------------------------------------- | ----------- |
| One day passes                            | -0.25       |
| Each overdue critical-path task, each day | -3          |

Why?

- The small per-day penalty encourages the agent to finish efficiently.
- The larger overdue penalty ensures the agent cannot ignore urgent work.

---

## Burnout Penalty

One of the most important tradeoffs in project management is speed versus sustainability.

Each employee has a burnout value $b_i \in [0,1]$ (0 = healthy, 1 = severely burned out). Working adds 0.15 per day (plus 0.10 on overtime days), idling or being away recovers 0.05 per day. Above 0.8 an employee works at half productivity, and the episode ends if every available employee reaches 0.9.

The step penalty uses the team average $\bar b$ over all employees (including the contractor and absent employees):

$$
P_{\text{burnout}} = 2 \max(0, \bar b - 0.6)
$$

| Average burnout | Raw penalty |
| --------------- | ----------- |
| 0.5             | 0           |
| 0.8             | -0.4        |
| 1.0             | -0.8        |

It applies every day the average is above 0.6, so sustained overwork keeps costing. Without it, the optimal policy would often be:

```text
Always maximize workload.
```

That is unrealistic and would produce poor long-term behavior.

---

## Reassignment Penalty

$$
P_{\text{reassign}} = 0.5\, S
$$

where $S$ is the number of employees whose accepted assignment today moved them off the task they were on at the start of the step, while that task is still `in_progress` after today's work. Rejected assignments and repeats aren't penalized, and moving someone off a task that finished today is free.

Switching also has a real cost in the simulation: an employee's first day on a new task runs at half productivity (ramp-up).

---

## Final Score

At the end of the project, the grader computes a final score. The score is not binary; it combines several dimensions of project success:

$$
F_{\text{base}} = 0.35C + 0.25T + 0.15B + 0.15H + 0.10S
$$

where:

- $C$ = project completion score.
- $T$ = deadline score.
- $B$ = budget score.
- $H$ = team health score.
- $S$ = stakeholder satisfaction.

Each term is in $[0,1]$, which keeps them comparable. $F_{\text{base}}$ is clamped to $[0,1]$; the medium and hard scenarios then apply the adjustments below, and the result is clamped to $[0,1]$ again.

**Quality (optional, scenario-level).** A scenario that turns on the `quality_tracking` mechanic adds a quality score $Q$, the share of the delivered effort that shipped without an escaped bug (README, "Optional Mechanics"), with weight $w_Q = 0.1$ (`QUALITY_WEIGHT` in `apm_env/graders/base_grader.py`):

$$
F_{\text{base}} = (1 - w_Q)(0.35C + 0.25T + 0.15B + 0.15H + 0.10S) + w_Q Q
$$

before the scenario adjustments. $Q$ is 0 when nothing was delivered, so idling can't collect it. Without the mechanic (every shipped scenario) $F_{\text{base}}$ is unchanged, which is why `SCORING_VERSION` stays 2; `graders/version.py` lists the rule. Scores with quality on are not comparable to scores without it.

**Failures are settled to the deadline.** An episode that ends early because the project failed (budget exhausted, full-team burnout collapse, deadlock, stall) is not graded as it stands: that would reward failing sooner, with fewer days of running costs and of stakeholders watching the project slip. Before grading, every remaining day up to `total_days` is settled as a day with no progress: the current team's running costs are charged (staff, and a contractor already hired; no overtime premium) and stakeholder satisfaction is updated against the schedule. Burnout is left as it is (no recovery credit for a collapsed team), no scheduled events happen, and the settled days (`ProjectState.settled_days`) count as used for the deadline score's early-finish bonus. The observation's `day` stays the day of the failure; its `settlement` field (`reason`, `days`, `cost`, `satisfaction_before`, `satisfaction_after`) and message report the settlement. A project that ends because all its work is resolved, or on the deadline, is graded as it stands. The test suite checks that a settled score never exceeds the score of the same project stood down and left idle to the deadline.

---

## Component Definitions

### Completion Score

Completion is weighted by each task's priority as the scenario defined it (`original_priority`), so escalation doesn't change it:

$$
C = \frac{\sum_{k \text{ done}} w_k}{\sum_{k \text{ in scope}} w_k}, \qquad w = \begin{cases} 4 & \text{critical} \\ 3 & \text{high} \\ 2 & \text{medium} \\ 1 & \text{low} \end{cases}
$$

In scope means every task except a cancelled buy-vs-build alternative. Deferred tasks, and tasks cut with the optional scope-negotiation mechanic (`dropped`), stay in scope and count as undelivered, so cutting work trades completion credit for focus. Tasks added during the episode (scheduled `add_task` events, and technical-debt bugs at `high` priority) count like any other.

---

### Deadline Score

$$
T = \begin{cases}
0 & \text{if any in-scope task on the scenario's critical path is unfinished} \\
0.8 + \min\left(\frac{\text{total days} - \text{day} - \text{settled days}}{\text{total days}}, 0.2\right) & \text{otherwise}
\end{cases}
$$

The critical path is the scenario's own (`original_is_critical_path`): tasks the agent escalated don't join it. The environment ends every episode by `total_days`, so there is no "late" case: a project that misses its deadline ends with critical-path work unfinished and scores 0. A project with tasks cut by the optional scope-negotiation mechanic (`dropped`) gets no early-finish bonus: at most 0.8 (see Risk 12).

Example (22-day project, critical path delivered):

| Finished on day | Score |
| --------------- | ----- |
| 22              | 0.80  |
| 20              | 0.89  |
| 17 or earlier   | 1.00  |

---

### Budget Score

Measured against the scenario's original budget $B_0$ (`budget_original`), not `budget_total`, so emergency funding never raises it. With spending $s$:

$$
B = \begin{cases}
0.7 + \min\left(0.3\, \frac{B_0 - s}{B_0}, 0.3\right) & \text{if } s \le B_0 \\
\max\left(0, 0.7 - \frac{s - B_0}{B_0}\right) & \text{if } s > B_0
\end{cases}
$$

Finishing on budget scores 0.7, savings add up to 0.3, and overspending (even if emergency funding covered it) costs one point per 100% over.

---

### Team Health Score

$$
H = \max\left(0, 1 - \frac{1}{N} \sum_i b_i\right)
$$

where $N$ is the number of employees at the end, including a hired contractor and anyone away.

---

### Stakeholder Satisfaction

$S$ starts at 1.0 and changes in two ways:

- **Every day**, it compares delivered progress with the share of the timeline used, $\text{day} / \text{total days}$ (with the optional `weekends` calendar, in working days). Progress is the effort-weighted share of the scenario's critical path that is done (each done task counts its `original_effort`; in-scope tasks only; a scenario without critical-path tasks is judged on all its tasks). On or ahead of schedule, $S$ rises by 0.02 (up to 1.0); behind it, $S$ falls by $0.1 \times$ the gap.
- **Emergency funding** (granted once per episode) costs 0.15 immediately.
- **A scope cut** (optional `scope_negotiation`) costs `scope_cut_satisfaction_cost` × priority share × the undelivered share.

$S$ stays in $[0,1]$. It changes no step reward; it only enters the final score.

**Several stakeholders (optional).** A scenario may define `stakeholders`, each with an `influence` and weights over the tasks they care about. Each stakeholder $k$ has their own satisfaction $S_k$, updated daily by the same rule against their own progress, $\sum_{t \text{ done}} w_{k,t} e_t / \sum_t w_{k,t} e_t$ over the in-scope tasks they weight ($e_t$ = `original_effort`). The $S$ the grader uses is the influence-weighted mean:

$$
S = \frac{\sum_k \text{influence}_k \, S_k}{\sum_k \text{influence}_k}
$$

Emergency funding lowers every $S_k$; a scope cut lowers only the stakeholders who weight the cut task (all of them if none does). Without stakeholders (every shipped scenario) $S$ is exactly the single-stakeholder value above; one stakeholder with weight 1 on every critical-path task reproduces it.

---

### Scenario Adjustments

The easy grader is $F_{\text{base}}$. The other two add event-aware terms, each applied in order and clamped to $[0,1]$:

| Scenario | Condition | Adjustment |
| -------- | --------- | ---------- |
| Medium | Payment integration (`task_6`) done | +0.05 |
| Hard | Compliance audit (`task_17`, added day 9) done | +0.03 |
| Hard | Vendor integration (`task_9`) done | +0.02 |
| Hard | Production hotfix (`task_16`, added day 7) done | +0.03 |
| Hard | Production hotfix present but not done | -0.08 |
| Hard | Average end burnout $\bar b > 0.6$ | $-0.25(\bar b - 0.6)$ |

### Hard Scenario: Extra Burnout Penalty

The hard grader subtracts an extra penalty when the team's average burnout $\bar b$ ends above 0.6, on top of the team-health component:

$$
P_{\text{hard burnout}} = 0.25 \max(0, \bar b - 0.6)
$$

This charges end-of-episode burnout twice on purpose. The team-health term $0.15 H$ is linear: every point of burnout costs the same whether the team ends at 0.3 or 0.95. The extra term makes the cost convex: the marginal cost is 0.15 per unit of burnout up to 0.6 and 0.40 per unit above it. That matches the simulator, where a team past 0.6 is close to its failure modes (productivity halves above 0.8, collapse at 0.9), and the hard scenario's purpose, which includes burnout control (its burnout check and key-person risk punish an exhausted team mid-episode). The 0.6 threshold is the same as the step reward's burnout threshold, so step shaping and the final score agree on where "too much" starts, and the extra term is at most 0.10, so it can't outweigh delivery.

---

## Why These Weights Were Chosen

The final score weights are intentionally asymmetric.

| Metric                   | Weight | Why                                       |
| ------------------------ | ------ | ----------------------------------------- |
| Completion               | 0.35   | The project must actually be delivered    |
| Deadline                 | 0.25   | Timeliness matters, but is not everything |
| Budget                   | 0.15   | Small overspend may be acceptable         |
| Team Health              | 0.15   | Avoid unhealthy management strategies     |
| Stakeholder Satisfaction | 0.10   | Captures business realism                 |

We deliberately avoid giving too much weight to budget or stakeholder satisfaction.

In real projects, a small budget increase is often acceptable if it prevents catastrophic delay.

Similarly, stakeholder satisfaction matters, but should not dominate core delivery outcomes.

---

## Reward Hacking Risks and Defenses

Each defense combines local shaping (step terms) with global accountability (final score).

### Risk 1: Complete Only Easy Tasks

An agent may try to maximize reward by finishing many small tasks.

Defense:

- critical tasks earn +5 instead of +2, and clearing blockers earns the unblock and critical-path bonuses,
- the completion score is priority-weighted,
- the deadline score is 0 unless the whole critical path is delivered.

---

### Risk 2: Constant Reassignment

An agent may repeatedly move employees between tasks to farm assignment rewards.

Defense:

- the skill-match bonus is small and counts each employee once per step; duplicate, rejected and restated (unchanged) assignments earn nothing,
- moving an employee off an unfinished task costs 0.5, which cancels the skill bonus the move could earn,
- the new task's first day runs at half productivity (ramp-up).

---

### Risk 3: Infinite Project Extension

An agent may delay forever while accumulating small positive rewards.

Defense:

- the episode ends after at most `total_days` steps,
- every day costs 0.25,
- the deadline score rewards finishing early and is 0 if the critical path isn't delivered.

---

### Risk 4: Exploit Burnout

An agent may force employees to work at maximum effort, or use overtime every day.

Defense:

- the step penalty applies every day the team average is above 0.6,
- burned-out employees (above 0.8) work at half speed, and a fully burned-out team ends the episode,
- the team-health component, plus the hard grader's extra penalty above 0.6,
- a collapse doesn't freeze the score: the days left to the deadline are settled with no progress (running costs, falling satisfaction) before grading, so collapsing the team sooner can't score better than collapsing it later.

---

### Risk 5: Ignore Important Work

An agent may sacrifice critical work to maximize short-term reward.

Defense:

- critical tasks have larger rewards, and overdue critical tasks cost 3 per day,
- stakeholder satisfaction tracks the effort delivered on the critical path,
- in the hard scenario, leaving the production hotfix undone costs 0.08 of the final score.

---

### Risk 6: Throwing Bodies at the Problem (The Mythical Man-Month)

An agent may try to assign everyone to the same task to finish it instantly, avoiding deadlines.

Defense:

- **Coordination tax**: a task's daily progress is the sum of its workers' contributions times $1 / (1 + 0.15(n - 1))$ for $n$ workers, so each worker contributes about 87% with two and 77% with three.
- **Counter-play**: if an agent accepts this tax and uses *pair programming* (2+ workers), the completed task never spawns a technical-debt bug, a deliberate strategic tradeoff.

---

### Risk 7: Escalate Everything to Critical

An agent may mark every task critical to raise its completion rewards and weights.

Defense:

- at most 3 tasks can be escalated per episode,
- completion rewards and every part of the final score use the scenario's original priority and critical flag, so escalation earns nothing; it can only add overdue penalties.

---

### Risk 8: Buy Budget With Emergency Funding

An agent may request funding repeatedly to look under budget.

Defense:

- funding is granted once per episode and costs 0.15 stakeholder satisfaction,
- the budget score is measured against the original budget, so funding never raises it.

---

### Risk 9: Farm Risk Mitigation

With the optional `risk_mitigation` mechanic, an agent may send `mitigate_risks` every day hoping it pays.

Defense:

- mitigation has no reward component: a mitigation day's dense reward equals the same day without it, and its only effect is a smaller disruption later,
- each risk can be mitigated once, before its trigger day, and only if a scheduled event is linked to it; repeats and late requests are refused at no cost,
- each mitigation costs budget (`risk_mitigation_cost`), which the budget score counts,
- with the mechanic off (every shipped scenario) every request is refused at no cost. The exploit suite (`tests/test_exploit_policies.py`) includes mitigation spam, alone and on top of the heuristic.

---

### Risk 10: Farm Days Off

An agent may rest employees to cut burnout penalties, or rest and return them to re-earn assignment bonuses.

Defense:

- a day off has no reward component: resting an idle employee earns exactly the idle reward,
- a rested employee keeps their task, so returning is not a new assignment and earns no skill-match bonus,
- the day's work is lost and the employee is still paid,
- the exploit suite includes resting everyone every day, the heuristic with the whole team off every other day, and the heuristic resting everyone at work whenever it moves no one; all score and earn less than the heuristic.

---

### Risk 11: Hire-and-Release Churn

With the optional `contractor_release` mechanic, an agent may hire a contractor and let them go to buy cheap capacity or a fresh, zero-burnout "team member".

Defense:

- the hiring fee is paid at once and never refunded, and hiring stays once per episode,
- a released contractor leaves the employee list, so they stop counting toward average burnout (team health and the burnout penalty),
- release has no reward component; with a lead time (`contractor_lead_time`), a contractor still to arrive isn't on the team at all,
- with the option off (every shipped scenario) release requests are refused at no cost; the exploit suite includes release spam on top of the heuristic, and `tests/test_contractor_hiring.py` checks that hire/release churn doesn't beat the heuristic on any scenario.

---

### Risk 12: Negotiate Work Away

With the optional `scope_negotiation` mechanic, an agent may cut tasks (`cut_scope`) to finish early, or split half-done tasks on the last day hoping for partial credit.

Defense:

- a cut task (`dropped`) stays in scope and counts as undelivered: it earns no completion credit at all, even for work already done on it (a split only lowers the satisfaction cost), so a cut never raises the completion score over leaving the work undone, and a done task always scores above the same task dropped (`tests/test_scope_negotiation.py` checks both on every scenario's final state),
- a project with dropped tasks earns no early-finish bonus (its deadline score is at most 0.8), so cutting the last open work can't buy the bonus,
- every cut costs stakeholder satisfaction (`scope_cut_satisfaction_cost` × priority share × undelivered share) and earns no reward,
- critical-path tasks and tasks other unfinished work depends on can't be cut, so a cut never skips a blocker or strands downstream work,
- with the option off (every shipped scenario) requests are refused at no cost. The exploit suite includes cut spam alone and on top of the heuristic; with the option on, neither beats the heuristic on any scenario, and cutting an extra task the heuristic delivers never beats delivering it.

---

## Known Gaps

These are known weaknesses of the current shaping, documented rather than hidden:

- **No idle-capacity penalty.** Leaving employees idle while workable tasks exist costs nothing directly; it only shows up as slower progress (and as burnout recovery).
- **Overdue penalty without explicit deadlines.** Critical-path tasks without a `deadline_day` can't become overdue before the episode ends, so the -3 penalty only applies to tasks with explicit deadlines.

---

## Discount Factor

The environment is designed for long-horizon reasoning, but it doesn't discount anything itself; $\gamma$ is a training choice.

We recommend:

$$
\gamma = 0.97
$$

Why?

- $\gamma < 0.9$ makes the agent too short-sighted for consequences that arrive days later.
- $\gamma > 0.99$ makes learning slower and noisier.
- Episodes last at most 22 steps, so $\gamma = 0.97$ still weighs the last day at about half the first.

With this discount factor, the agent can learn that:

- using overtime today may create burnout later,
- rushing a task with a poor skill match may spawn a bug two to four days later,
- delaying a dependency now may cause future delay,
- investing in the right task early may create larger downstream reward.

---

## Summary

Each step returns

$$
R_t = \operatorname{clip}\left(\frac{R_{\text{progress}} + R_{\text{efficiency}} - P_{\text{delay}} - P_{\text{burnout}} - P_{\text{reassign}}}{40}, -1, 1\right) \; \left(+\, 20F \text{ on the final step}\right)
$$

and the episode ends with

$$
F = \operatorname{clip}\left(0.35C + 0.25T + 0.15B + 0.15H + 0.10S + \text{scenario adjustments}, 0, 1\right)
$$

The return $\sum_t \gamma^t R_t$ already includes the outcome through the terminal reward; trainers choose $\gamma$.

This design rewards the agent not only for finishing the project, but for finishing it the way a strong human project manager would: critical work first, the right people on the right tasks, a sustainable pace, and a budget that holds.
