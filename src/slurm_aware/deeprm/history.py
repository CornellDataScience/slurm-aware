"""Import allocation-level Slurm accounting and a fixed partition inventory."""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TextIO

from slurm_aware.deeprm.slurm_state import Candidate, Node, read_nodes, resources, tres

FIELDS = (
    "JobID Partition State Submit Eligible Start End ElapsedRaw TimelimitRaw "
    "ReqNodes NNodes ReqTRES AllocTRES NodeList Constraints Reservation Restarts Suspended"
).split()


@dataclass(frozen=True)
class HistoricalJob:
    request: Candidate
    eligible: int
    start: int
    end: int
    node: str

    @property
    def runtime(self) -> int:
        return self.end - self.start


def inventory(snapshot: dict, partition: str) -> dict[str, Node]:
    """Use configured capacities. Capture-time occupancy is unrelated to the trace."""
    if (
        not isinstance(snapshot, dict)
        or snapshot.get("errors")
        or not isinstance(snapshot.get("nodes"), list)
    ):
        raise ValueError("expected a successful scontrol JSON nodes export or adapter snapshot")
    rows = [
        dict(
            row,
            state=["IDLE"],
            reservation="",
            gres_drained="",
            alloc_cpus=0,
            alloc_memory=0,
            tres_used="gres/gpu=0",
            gres_used="",
        )
        for row in snapshot["nodes"]
    ]
    return read_nodes(rows, partition)


def timestamp(value: str) -> int:
    # Standard sacct timestamps are local time. The export recipe sets TZ=UTC.
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


class Excluded(Exception):
    """A single accounting row cannot be represented in this replay."""


def import_job(row: dict, nodes: dict[str, Node], partition: str) -> HistoricalJob:
    if "." in row["JobID"]:
        raise Excluded("job_step")
    if row["Partition"] != partition:
        raise Excluded("other_partition")
    if not row["JobID"].isascii() or not row["JobID"].isdigit() or int(row["JobID"]) == 0:
        raise Excluded("array_heterogeneous_or_invalid_id")
    if row["State"] != "COMPLETED":
        raise Excluded("state_" + (row["State"].split() or ["unknown"])[0].lower())
    if row["NNodes"] != "1" or row["ReqNodes"] != "1":
        raise Excluded("non_single_node")
    if row["Constraints"] or row["Reservation"]:
        raise Excluded("constraint_or_reservation")
    if row["Restarts"] != "0" or row["Suspended"] != "00:00:00":
        raise Excluded("restarted_or_suspended")
    try:
        minutes = int(row["TimelimitRaw"])
        if not 0 < minutes < 2**32 - 2:
            raise ValueError
    except ValueError:
        raise Excluded("missing_or_unlimited_time_limit") from None
    try:
        submit, eligible, start, end = (
            timestamp(row[k]) for k in ("Submit", "Eligible", "Start", "End")
        )
        if not 0 < submit <= eligible <= start < end or end - start != int(row["ElapsedRaw"]):
            raise ValueError
    except (ValueError, OverflowError):
        raise Excluded("invalid_timing") from None
    try:
        req, alloc = tres(row["ReqTRES"]), tres(row["AllocTRES"])
        allowed = {"node", "cpu", "mem", "gres/gpu", "billing"}
        if req.get("node", "1") != "1" or alloc.get("node", "1") != "1":
            raise Excluded("non_single_node")
        if set(req) - allowed or any(
            k not in allowed and not k.startswith("gres/gpu:") for k in alloc
        ):
            raise Excluded("unsupported_tres")
        demand = resources(req)
        if min(demand[0], demand[2]) <= 0:
            raise ValueError
        if resources(alloc) != demand:
            raise Excluded("allocation_differs_from_request")
    except (ValueError, KeyError):
        raise Excluded("invalid_tres") from None
    node = nodes.get(row["NodeList"])
    if node is None or any(d > c for d, c in zip(demand, node.capacity)):
        raise Excluded("observed_placement_outside_inventory")
    return HistoricalJob(
        Candidate(int(row["JobID"]), submit, demand, minutes * 60), eligible, start, end, node.name
    )


def read_accounting(stream: TextIO, nodes: dict[str, Node], partition: str):
    reader = csv.DictReader(stream, delimiter="|")
    names = reader.fieldnames or []
    canonical = {f.lower(): f for f in FIELDS}
    reader.fieldnames = [canonical.get(n.strip().lower(), n.strip()) for n in names]
    missing = set(FIELDS) - set(reader.fieldnames)
    if missing or len(set(reader.fieldnames)) != len(names):
        raise ValueError(f"invalid sacct header (missing or duplicate fields): {sorted(missing)}")
    jobs, excluded = {}, Counter()
    for row in reader:
        if None in row or None in row.values():
            raise ValueError(f"wrong field count on sacct line {reader.line_num}")
        try:
            job = import_job({k: v.strip() for k, v in row.items()}, nodes, partition)
        except Excluded as exc:
            excluded[str(exc)] += 1
            continue
        if job.request.id in jobs:
            raise ValueError(
                f"duplicate replayable job ID {job.request.id} on line {reader.line_num}"
            )
        jobs[job.request.id] = job
    return jobs, {
        "rows": len(jobs) + excluded.total(),
        "included_jobs": len(jobs),
        "excluded": dict(excluded),
    }
