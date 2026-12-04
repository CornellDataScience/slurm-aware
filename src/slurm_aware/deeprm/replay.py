"""Compare a frozen DeepRM checkpoint and queue heuristics on historical Slurm jobs."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from bisect import insort
from collections import defaultdict, deque
from dataclasses import dataclass, replace
from heapq import heappop, heappush
from pathlib import Path

import numpy as np

from slurm_aware.deeprm.adapter import AdapterPolicy, decision_view, policy_choice
from slurm_aware.deeprm.history import HistoricalJob, inventory, read_accounting
from slurm_aware.deeprm.slurm_state import Candidate, Node


@dataclass(frozen=True)
class Placement:
    start: int
    node: str


def select_slot(
    strategy: str,
    policy: AdapterPolicy,
    nodes: dict[str, Node],
    running: dict[int, dict],
    pending: list[Candidate],
    now: int,
    tick: int,
) -> dict | None:
    """The policy boundary accepts only requests and observable allocation estimates."""
    obs, slots = decision_view(policy, nodes, list(running.values()), pending, now, tick)
    if strategy == "deeprm":
        choice = policy_choice(policy, obs, slots)
        return slots[choice["model_action"] - 1] if choice["job_id"] is not None else None
    if strategy == "fifo":
        return slots[0] if slots[0]["fits"] else None
    if strategy == "sjf":
        fitting = (s for s in slots if s["fits"])
        return min(fitting, key=lambda s: pending[s["slot"] - 1].seconds, default=None)
    raise ValueError(f"unknown strategy {strategy}")


def simulate(
    jobs: dict[int, HistoricalJob],
    inventory_nodes: dict[str, Node],
    policy: AdapterPolicy,
    strategy: str,
    tick: int,
    cutoff: int,
) -> dict[int, Placement]:
    arrivals = deque(sorted(jobs.values(), key=lambda job: (job.eligible, job.request.id)))
    now = arrivals[0].eligible
    nodes = inventory_nodes.copy()
    pending: list[Candidate] = []
    placements: dict[int, Placement] = {}
    running = {}
    completions: list[tuple[int, int]] = []
    while now < cutoff:
        while completions and completions[0][0] == now:
            _, job_id = heappop(completions)
            node = nodes[running.pop(job_id)["nodes"]]
            used = tuple(u - d for u, d in zip(node.used, jobs[job_id].request.demand))
            nodes[node.name] = replace(node, used=used)
        while arrivals and arrivals[0].eligible == now:
            insort(pending, arrivals.popleft().request, key=lambda j: (j.submitted, j.id))

        while pending:
            slot = select_slot(strategy, policy, nodes, running, pending, now, tick)
            if slot is None:
                break
            request = pending.pop(slot["slot"] - 1)
            # All policies use the same deterministic placement on heterogeneous nodes.
            node = nodes[slot["nodes_with_capacity"][0]]
            used = tuple(u + d for u, d in zip(node.used, request.demand))
            nodes[node.name] = replace(node, used=used)
            placements[request.id] = Placement(now, node.name)
            cpus, gpus, mib = request.demand
            running[request.id] = {
                "job_state": ["RUNNING"],
                "job_id": request.id,
                "nodes": node.name,
                "tres_alloc_str": f"cpu={cpus},gres/gpu={gpus},mem={mib}M",
                "end_time": now + request.seconds,
            }
            heappush(completions, (now + jobs[request.id].runtime, request.id))
        now = min(
            arrivals[0].eligible if arrivals else cutoff,
            completions[0][0] if completions else cutoff,
            cutoff,
        )
    return placements


def summarize(
    jobs: dict[int, HistoricalJob],
    placements: dict[int, Placement],
    nodes: dict[str, Node],
    begin: int,
    cutoff: int,
) -> dict:
    """Right-censor every job at the common cutoff, including jobs never started."""
    schedule = []
    waits, slowdowns = [], []
    busy = [0, 0, 0]
    completed = 0
    last_end = begin
    for job_id, job in sorted(jobs.items()):
        placement = placements.get(job_id)
        start = end = None
        node = None
        elapsed = 0
        if placement is not None:
            start, node = placement.start, placement.node
            elapsed = min(job.runtime, cutoff - start)
            if start + job.runtime <= cutoff:
                end = start + job.runtime
                last_end = max(last_end, end)
                completed += 1
        wait = (start if start is not None else cutoff) - job.eligible
        waits.append(wait)
        slowdowns.append(((end if end is not None else cutoff) - job.eligible) / job.runtime)
        for i, amount in enumerate(job.request.demand):
            busy[i] += elapsed * amount
        schedule.append({"job_id": job_id, "node": node, "start": start, "end": end})
    capacity = tuple(map(sum, zip(*(n.capacity for n in nodes.values()))))
    return {
        "started": len(placements),
        "completed": completed,
        "pending": len(jobs) - len(placements),
        "running": len(placements) - completed,
        "median_wait_seconds": float(np.median(waits)),
        "p95_wait_seconds": float(np.percentile(waits, 95)),
        "mean_slowdown": float(np.mean(slowdowns)),
        "wait_censored": len(placements) < len(jobs),
        "slowdown_censored": completed < len(jobs),
        "makespan_seconds": last_end - begin if completed == len(jobs) else None,
        "allocation_utilization": {
            name: usage / ((cutoff - begin) * cap) if cap else None
            for name, usage, cap in zip(("cpu", "gpu", "memory"), busy, capacity)
        },
        "schedule": schedule,
    }


def observed_capacity_conflicts(jobs: dict[int, HistoricalJob], nodes: dict[str, Node]):
    """Detect capture-time capacities incompatible with concurrent recorded allocations."""
    changes = defaultdict(list)
    for job in jobs.values():
        demand = job.request.demand
        changes[job.node].extend(((job.start, 1, demand), (job.end, -1, demand)))
    conflicts = []
    for name, events in sorted(changes.items()):
        used = [0, 0, 0]
        # Release before allocating at a shared timestamp.
        for _, sign, demand in sorted(events):
            used = [u + sign * d for u, d in zip(used, demand)]
            if any(u > c for u, c in zip(used, nodes[name].capacity)):
                conflicts.append(name)
                break
    return conflicts


def compare(accounting: bytes, node_json: bytes, policy: AdapterPolicy, partition: str, tick: int):
    if tick < 1:
        raise ValueError("tick-seconds must be positive")
    nodes = inventory(json.loads(node_json), partition)
    jobs, coverage = read_accounting(io.StringIO(accounting.decode("utf-8-sig")), nodes, partition)
    report = {
        "version": 1,
        "partition": partition,
        "tick_seconds": tick,
        "model_sha256": policy.digest,
        "accounting_sha256": hashlib.sha256(accounting).hexdigest(),
        "inventory_sha256": hashlib.sha256(node_json).hexdigest(),
        "coverage": coverage,
        "window": None,
        "observed_slurm": None,
        "simulated": {},
        "inventory": {
            n.name: dict(zip(("cpu", "gpu", "memory_mib"), n.capacity)) for n in nodes.values()
        },
        "observed_capacity_conflicts": observed_capacity_conflicts(jobs, nodes),
    }
    if not jobs:
        return report
    begin = min(j.eligible for j in jobs.values())
    cutoff = max(j.end for j in jobs.values())
    report["window"] = {"first_eligible": begin, "last_observed_end": cutoff}
    measured = {job_id: Placement(j.start, j.node) for job_id, j in jobs.items()}
    report["observed_slurm"] = summarize(jobs, measured, nodes, begin, cutoff)
    for row in report["observed_slurm"]["schedule"]:
        job = jobs[row["job_id"]]
        row.update(
            submit=job.request.submitted,
            eligible=job.eligible,
            time_limit_seconds=job.request.seconds,
            requested_cpu=job.request.demand[0],
            requested_gpu=job.request.demand[1],
            requested_memory_mib=job.request.demand[2],
        )
    for strategy in ("deeprm", "fifo", "sjf"):
        placements = simulate(jobs, nodes, policy, strategy, tick, cutoff)
        report["simulated"][strategy] = summarize(jobs, placements, nodes, begin, cutoff)
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accounting", type=Path, required=True, help="sacct --parsable2 export")
    parser.add_argument(
        "--nodes", type=Path, required=True, help="scontrol JSON or adapter snapshot"
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--partition", required=True)
    parser.add_argument("--tick-seconds", type=int, required=True)
    args = parser.parse_args(argv)
    try:
        report = compare(
            args.accounting.read_bytes(),
            args.nodes.read_bytes(),
            AdapterPolicy.load(args.checkpoint),
            args.partition,
            args.tick_seconds,
        )
        print(json.dumps(report, indent=2, allow_nan=False))
        if not report["coverage"]["included_jobs"]:
            print("no replayable jobs; see coverage in the JSON report", file=sys.stderr)
            return 1
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        print(f"replay error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
