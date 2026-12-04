# Compare DeepRM with Slurm job history

`slurm-deeprm-replay` reads a Slurm accounting export and a node inventory. It
reports the recorded Slurm schedule, then replays the same eligible jobs under a
frozen DeepRM checkpoint, FIFO, and shortest-job-first. All computation runs
locally. Cluster access is needed only to collect the two input files.

## Try the example

From the repository root, point `checkpoint` at an image policy accepted by the
[adapter](slurm-adapter.md). The example below uses the output of the
[small training run](../README.md#small-pipeline-check). If you have the Orca
deployment bundle, you can also use its extracted `best.pt`.

```sh
checkpoint=artifacts/deeprm/smoke/best.pt
uv run --locked --extra deeprm slurm-deeprm-replay \
  --checkpoint "$checkpoint" --partition compute --tick-seconds 60 \
  --accounting examples/slurm/compute-accounting.psv \
  --nodes examples/slurm/compute-snapshot.json > report.json
```

The synthetic export has five rows. Three jobs enter the comparison. At second
10, a GPU job is waiting and a CPU-only job fits on the other worker. FIFO
starts the CPU job at second 120. SJF starts it at second 10. The example's
recorded start is second 20. DeepRM's choice depends on the supplied weights.

## Collect the inputs on Orca

Use an interval with settled accounting and adjust the dates and partition as
needed. Capture all visible states so the importer can report exclusions. Use
UTC and keep the header. The commands use fields available in Slurm 24.11.
Check `sacct --helpformat` if the installed client reports an unknown field.

```sh
fields=JobID,Partition,State,Submit,Eligible,Start,End,ElapsedRaw,TimelimitRaw,ReqNodes,NNodes,ReqTRES,AllocTRES,NodeList,Constraints,Reservation,Restarts,Suspended
TZ=UTC SLURM_TIME_FORMAT=standard sacct --local --allusers --allocations \
  --parsable2 --noconvert --partition=compute \
  --starttime=2026-11-01T00:00:00 --endtime=2026-11-08T00:00:00 \
  --format="$fields" > accounting.psv
scontrol --json show nodes > nodes.json
```

Check with the operator how much history is retained, whether your account can
see the partition's jobs across users, and whether accounting tracks GPUs in
requested and allocated TRES. A site that omits GPU accounting can make GPU jobs
look like CPU-only jobs. Any captured inventory from the period is preferable to
a present-day snapshot. The command also accepts the adapter's saved snapshot.
Copy the two files locally and substitute their paths in the example command.
[Slurm accounting fields and access](https://slurm.schedmd.com/sacct.html)

## Interpret the report

- `coverage` counts every input row and groups exclusions by reason. The cohort
  consists of completed, single-node jobs with finite limits, complete timings,
  and matching requested and allocated CPU, generic GPUs, and memory. The
  recorded node must exist and fit the job. Steps, arrays, restarts, suspensions,
  explicit feature constraints and reservations are examples of exclusions.
  Missing input columns and duplicate included IDs produce errors. Zero eligible
  rows produces a coverage report and exits with status 1.
- `observed_slurm` uses recorded start times and placements for the included jobs.
  `simulated` contains independent schedules for each policy. Join schedules on
  `job_id`. The observed row carries submission, eligibility, requested resources
  and the time limit. The report records the input and checkpoint hashes.
- The common window starts at the earliest included eligibility time and ends at
  the last included observed completion. These boundaries can extend outside
  the accounting query dates for overlapping jobs. The simulation starts empty
  with the inventory's configured node capacities available throughout. Node
  outages, excluded workloads, changes to job requests, fair-share, dependencies
  beyond recorded eligibility, and Slurm backfill reservations can affect the
  historical results. `observed_capacity_conflicts` lists nodes whose concurrent
  recorded allocations exceed the supplied capacity.
- Each policy acts at arrivals and completions and can start several jobs at
  one timestamp. They share the adapter's visible slots and fit checks. Placement
  uses the first fitting node sorted by name. FIFO waits for the oldest visible
  job. SJF chooses the fitting visible job with the shortest submitted time limit.
  DeepRM forecasts running jobs using simulated start plus the requested limit.
  The engine releases resources after the recorded runtime, assuming it stays
  the same on any fitting node. WAIT advances to the next event or the cutoff.
- `median_wait_seconds` and `p95_wait_seconds` measure time from eligibility
  to start. `mean_slowdown` is mean time from eligibility to completion divided
  by recorded runtime. Every job contributes. For pending jobs the queue wait
  is measured through cutoff. For unfinished jobs slowdown is a lower bound.
  The flags `wait_censored` and `slowdown_censored` mark these cases. Read the
  metrics with the completed, running, and pending counts.
  A null schedule start means still pending. A null end means unfinished.
- `allocation_utilization` is the fraction of fixed inventory resource-seconds
  allocated to the cohort over the common window. Hardware activity would
  require telemetry. If two runs finish the same entire cohort, their allocation
  fractions are equal by construction. Waits and makespan can still differ.
  Makespan is measured from first eligibility through last completion for runs
  that finish all jobs.

To compare checkpoints, run the command twice with the same accounting file,
inventory and tick length. Match the hashes for the two input files and compare
the `simulated.deeprm` results. Use held-out dates when evaluating a model
trained on earlier cluster history.
