# Slurm policy adapter

`slurm-deeprm-adapt` loads a trained image policy on CPU and recommends one pending
job in a named partition. Each invocation takes one snapshot and prints one JSON
object to stdout. Slurm retains placement and scheduling authority. A controller
plugin could consume this contract to influence job priority.

## Replay a decision

From the repository root, use an existing compatible checkpoint. To create one on
a fresh checkout, run the small training command in the [README](../README.md#small-pipeline-check).

```sh
uv run --locked --extra deeprm slurm-deeprm-adapt \
  --checkpoint artifacts/deeprm/smoke/best.pt --partition compute --tick-seconds 60 \
  --snapshot examples/slurm/compute-snapshot.json
```

The [example snapshot](../examples/slurm/compute-snapshot.json) has two workers.
Job 4101 needs six CPUs and one GPU together. The worker with a free GPU only has
four free CPUs. Jobs 4102 and 4103 fit. The exact recommendation depends on the
checkpoint; a masked model can pick either fitting job or WAIT.

## Read a live cluster

Run on a host with an authenticated Slurm client that can see the partition's
nodes and queue. This uses `scontrol --json show nodes` and `squeue --local --all --json`.
The format follows the [Slurm 24.11 JSON data parser](https://github.com/SchedMD/slurm/blob/slurm-24-11-0-1/src/plugins/data_parser/v0.0.42/parsers.c).
Confirm the installed client's field names and resource accounting with a captured
snapshot. Slurm releases and site configurations can differ.

```sh
uv run --locked --extra deeprm slurm-deeprm-adapt \
  --checkpoint artifacts/deeprm/smoke/best.pt --partition compute --tick-seconds 60 \
  --live --save-snapshot /tmp/compute-snapshot.json
```

The optional capture file must be new. It stores the decision inputs, omitting
job commands, paths and user names. Pass it to `--snapshot` to replay the decision.
Both queries have a ten-second timeout and the observation is dated from the first
read. Live state can change between the reads and after inference.

## Decision contract

A version 1 result includes `decision` (`prefer` or `abstain`), nullable `job_id`,
`reason`, and the original `model_action`. It also reports visible slot IDs, nodes
with observed single-node capacity, backlog length, and counts of excluded jobs.
`source`, `partition`, the snapshot and checkpoint hashes, `captured_at`, and
`expires_at` identify the input and validity interval. Replay preserves the
capture timestamp. CLI errors return nonzero with a diagnostic on stderr.

A future priority consumer should accept only live, unexpired recommendations
for its own cluster/partition, recheck job eligibility, and let an abstention,
expired result or failed read clear any previous preference. The default TTL is
60 seconds. The adapter itself only reads from Slurm.

## How the checkpoint sees the partition

- Supports version 1 image checkpoints from main and the version 2 CPU/GPU/memory
  image MLP from the observation experiment. Masked checkpoints choose among
  physically fitting, model-representable slots plus WAIT. For unmasked checkpoints
  a choice of an empty or non-fitting slot yields an abstention.
- Pending candidates are sorted by submission time and job ID. Each recommendation
  carries its own slot map. Plain, finite-time, single-node requests compete for
  the visible slots. Arrays, explicit host lists, typed GPU requests, features,
  dependencies and reserved jobs are outside this version's candidate set.
  Slurm remains authoritative for all eligibility and placement rules.
- CPU counts, generic GPU counts and MiB are scaled relative to configured totals
  in the named partition. Demand and cumulative occupancy round up to the model's
  resource units. Fit is checked both on an individual usable node in physical
  units and in the pooled model. Drained or otherwise unavailable capacity stays
  occupied. Node allocation counters must reflect resources charged by Slurm.
- `--tick-seconds` is an explicit deployment choice. Pending jobs use their Slurm
  time limit as a runtime estimate, clipped to the checkpoint lookahead. The
  occupancy forecast uses reported end times for attributable running jobs on
  individual nodes. Shared-partition or hidden allocations, including multi-node
  allocations without individual attribution, stay occupied for the full window
  when their release time cannot be resolved. Future reservations and actual job
  runtimes are unknown. These conversions affect decisions and should be
  evaluated on cluster traces.
