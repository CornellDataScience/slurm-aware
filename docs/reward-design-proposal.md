# Proposed scheduling reward: slowdown, fairness, and utilization

This is a design proposal for discussion, not an implementation specification. The starting point is to minimize total slowdown, add protection against excessive waiting, and evaluate utilization separately until we identify a useful utilization incentive. No environment behavior changes are proposed yet.

## Context: how the environment charges rewards

In `src/slurm_aware/deeprm/env.py`, successfully scheduling a job does not advance time and returns zero reward. Other actions advance time to the next event or the episode limit. The current active reward is `response_time(elapsed)`; `deeprm_baseline_reward(elapsed)` provides the existing slowdown formulation.

We should preserve the principle of charging costs for elapsed simulated time. Otherwise, two schedules that spend the same amount of time in the same state could receive different rewards merely because they take different numbers of actions.

The proposed reward is negative cost: a larger penalty produces a more negative reward, and the agent tries to maximize its return, the sum of rewards across an episode.

## 1. Slowdown: measure delay relative to job duration

For job j, let:

- `p_j` be its execution duration.
- `A_j` be its arrival time.
- `F_j` be its finish time.

Its response time is `F_j - A_j`: all time from arrival through completion. Its slowdown is:

```text
slowdown_j = (F_j - A_j) / p_j
```

A job that starts immediately has slowdown 1. A job that waits for twice its execution duration before starting has slowdown 3. Slowdown captures how large a delay feels relative to the work requested.

For an interval of length `Δt` between events, use:

```text
C_slowdown = Δt × sum(1 / p_j for every job in the system)
```

"In the system" includes running jobs, visible waiting jobs, and backlogged jobs. Jobs that have not arrived are excluded.

Each job accumulates cost at rate `1 / p_j` until it finishes. Over a completed episode, these costs sum to total slowdown. This gives the agent a reason to finish jobs promptly, particularly short jobs for which a small absolute wait represents a large relative delay.

The tradeoff is that long jobs can repeatedly lose priority to short jobs. The fairness term addresses that possibility.

## 2. Fairness: protect jobs from excessive waiting

The initial proposal interprets fairness as protection against starvation: a job should become increasingly costly to postpone as it waits. It does not yet address fairness between users or accounts.

For a waiting job, define its normalized age at simulated time `u`:

```text
age_j(u) = (u - A_j) / s_j
```

The scale `s_j` expresses how much waiting is considered substantial:

| Choice of scale | Meaning | Tradeoff |
| --- | --- | --- |
| A common time scale for all jobs | Equal absolute waits receive equal treatment | Gives long jobs an aging signal independent of their duration |
| `p_j` | Equal waits relative to duration receive equal treatment | Can strongly favor short jobs, overlapping with slowdown |
| `max(p_j, p_min)` | Relative waiting, with a floor on the duration scale | Limits sensitivity to very short jobs but remains size dependent |

For the first experiment, a common scale is a useful candidate because it directly complements slowdown's preference for short jobs. This remains a decision to discuss.

Choose a tolerance threshold `τ` and define the instantaneous penalty rate:

```text
fairness_rate_j(u) = max(0, age_j(u) - τ)^2
```

The threshold makes the extra penalty zero during an initial waiting allowance of `τ × s_j`. After that allowance, the square makes further delay progressively more expensive. Ordinary waiting is already charged by the slowdown term; this additional term emphasizes excessive waiting.

For example, with `s_j = 10` time units and `τ = 2`, the allowance is 20 time units. At waits of 30 and 40 units, the penalty rates are 1 and 4, respectively. These are rates of cost accumulation, not complete step penalties.

The interval cost is:

```text
C_fairness = integral from t to t + Δt of
             sum(fairness_rate_j(u) for every waiting job at u) du
```

Both visible and backlogged waiting jobs count. Running jobs do not count: after a job starts, its execution duration should not itself be treated as unfair waiting.

The integral matters because age grows throughout an interval. A future implementation should account for that growth and for crossing the threshold within an interval. Multiplying the rate at the beginning of an interval by its length would only be an approximation and could undercharge long intervals.

This is a soft preference, not a hard maximum-wait guarantee. A strict service guarantee would require an explicit scheduling constraint or priority rule.

Equalizing slowdown variance is not the initial fairness objective. Similar slowdowns can still mean poor service for everyone, while an aging penalty directly expresses concern for jobs that have waited too long.

## 3. Utilization: distinguish useful incentives from fixed work

For resource `r`, define:

```text
U_r(u) = occupied capacity of resource r at time u / total capacity of resource r
```

Utilization is the fraction of available capacity in use. For a multi-resource cluster, weights `v_r` can express which resources matter most, with nonnegative weights summing to 1.

A natural bonus would be:

```text
B_utilization = integral from t to t + Δt of sum(v_r × U_r(u)) du
```

However, if every job completes, and execution durations and resource demands are fixed, the total occupied resource-time is fixed. With fixed resource weights and no discounting, this bonus adds the same total return to every completed schedule. Moving work earlier changes when the bonus arrives, but not its total.

Average utilization can still differ because schedules can finish at different times. A fixed total occupancy bonus does not capture that difference. Discounting and episode truncation also change the argument, but introduce different incentives that need deliberate evaluation.

For the initial design, report utilization as an evaluation metric. If it must enter the reward directly, first choose the behavior it should encourage. One candidate is penalizing avoidable idling while a waiting job could start. This needs careful definition: temporarily leaving resources free can help an old, large job start sooner, and full occupancy of one resource can coexist with unused capacity in another.

## 4. Combine costs using interpretable scales

The proposed starting reward is:

```text
r_t = -α × (C_slowdown / S_slowdown)
      -β × (C_fairness / S_fairness)
```

- `α` controls the emphasis on total slowdown.
- `β` controls how much extra cost the scheduler accepts to protect jobs with excessive waits.
- `S_slowdown` and `S_fairness` are fixed positive reference scales that make the costs numerically comparable.

Without scaling, a larger numerical range can dominate the reward even when its weight looks small. Reference scales should be chosen from representative baseline runs using training workloads, then held fixed during an experiment. Scaling should not change based on the current policy's performance. Avoid dividing each interval cost by its own elapsed time: that would discard the time weighting the design relies on.

Start with `α = 1` and compare a small sweep of `β` values, including zero. Select the tradeoff based on observed scheduling outcomes. A utilization coefficient should be introduced only after its corresponding objective is defined.

## 5. Decisions to settle together

1. **Meaning of fairness:** prevent excessive absolute waits, limit relative delays, or allocate service fairly between users? User fairness requires grouping jobs and defining an entitlement or service share.
2. **Age scale:** should the first experiment use a common waiting-time scale, duration, or a duration with a floor?
3. **Tolerance:** how long is an acceptable wait before the extra penalty begins?
4. **Tradeoff:** how much increase in mean slowdown is acceptable to improve the worst waits?
5. **Utilization goal:** is utilization primarily a reported outcome, or do we need an explicit incentive for a particular form of resource use?

## 6. Evaluation plan before adopting the reward

Compare the existing response-time reward, the slowdown-only reward, and slowdown plus aging on the same workload sets. Include short-job-heavy workloads, mixed job sizes, sustained arrivals, and jobs with different resource demands.

Report:

- Mean slowdown, plus upper-percentile slowdown to expose poorly served jobs.
- Median, upper-percentile, and maximum waiting time.
- Completed and unfinished job counts, episode duration, and truncation frequency.
- Time-weighted utilization for each resource, with the measurement window stated.
- Each reward component separately, so a combined score cannot conceal a worsening metric.

For truncated episodes, include unfinished jobs' waiting so far and partial slowdown explicitly as lower bounds. Excluding those jobs can make a policy look better by postponing difficult work beyond the episode limit. Check whether the proposed reward creates that incentive before interpreting a higher return as an improvement.

For the first comparison, use undiscounted episode return (`gamma = 1`) to preserve the direct relationship between accumulated slowdown cost and total slowdown. If training uses discounting, revisit that interpretation: future costs receive less weight, which can change the incentive to postpone work.

The next step is to agree on the fairness definition and the acceptable efficiency tradeoff. Those choices determine the age scale, threshold, and weight worth testing.
