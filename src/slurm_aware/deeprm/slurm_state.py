"""Read scheduling state from Slurm's job_info and node_info JSON records."""

from __future__ import annotations

import json
import re
import subprocess
import time
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal

# Keep replay files free of job commands, paths, environment variables and user names.
NODE_FIELDS = """partitions name tres effective_cpus specialized_memory state reservation
gres_drained gres_used gres tres_used alloc_cpus alloc_memory""".split()
JOB_FIELDS = """job_state partition state_reason hold priority eligible_time node_count max_nodes
array_job_id het_job_id required_nodes excluded_nodes features batch_features dependency resv_name
licenses cluster_features tres_per_task tres_per_socket tres_per_job array_task_string tres_req_str
tres_per_node time_limit submit_time job_id nodes end_time tres_alloc_str shared""".split()

# Physical units throughout this module, in checkpoint resource order.
Resources = tuple[int, int, int]  # logical CPUs, GPUs, MiB


def capture() -> dict:
    """Two read-only local-controller queries. Date the result from the earlier read."""
    snapshot = {"version": 1, "captured_at": int(time.time())}
    for command, key in (
        (["scontrol", "--json", "show", "nodes"], "nodes"),
        (["squeue", "--local", "--all", "--json"], "jobs"),
    ):
        response = subprocess.run(command, capture_output=True, text=True, timeout=10)
        if response.returncode:
            raise ValueError(f"{command[0]} failed: {response.stderr.strip()}")
        payload = json.loads(response.stdout)
        if (
            not isinstance(payload, dict)
            or payload.get("errors")
            or not isinstance(payload.get(key), list)
        ):
            raise ValueError(f"{command[0]} returned errors or missing {key}")
        if not all(isinstance(row, dict) for row in payload[key]):
            raise ValueError(f"{command[0]} returned malformed {key}")
        fields = NODE_FIELDS if key == "nodes" else JOB_FIELDS
        snapshot[key] = [{k: row[k] for k in fields if k in row} for row in payload[key]]
    return snapshot


def number(value) -> int | None:
    """Slurm JSON represents optional integers as {set, infinite, number}."""
    if isinstance(value, dict):
        if value.get("set") is not True or value.get("infinite"):
            return None
        value = value.get("number")
    return value if type(value) is int and value >= 0 else None


def tres(text: str) -> dict[str, str]:
    if not isinstance(text, str):
        raise ValueError("expected a Slurm TRES string")
    result = {}
    for item in filter(None, text.split(",")):
        key, sep, value = item.partition("=")
        if not sep or not value or key in result:
            raise ValueError(f"invalid TRES entry: {item}")
        result[key] = value
    return result


def resources(fields: dict[str, str]) -> Resources:
    mem = re.fullmatch(r"(\d+(?:\.\d+)?)([KMGT]?)", fields.get("mem", ""), re.I)
    if not mem:
        raise ValueError("missing or invalid memory in TRES")
    multiplier = {"K": Decimal(1) / 1024, "": 1, "M": 1, "G": 1024, "T": 1024**2}
    mib = Decimal(mem[1]) * multiplier[mem[2].upper()]
    # Reject fractional MiB: rounding in the wrong direction can overstate availability.
    if mib != int(mib):
        raise ValueError("fractional MiB not supported")
    typed_gpu = sum(int(v) for k, v in fields.items() if k.startswith("gres/gpu:"))
    cpu, gpu = int(fields["cpu"]), int(fields.get("gres/gpu", typed_gpu))
    if min(cpu, gpu) < 0 or typed_gpu > gpu:
        raise ValueError("invalid CPU/GPU count")
    return cpu, gpu, int(mib)


@dataclass(frozen=True)
class Node:
    name: str
    capacity: Resources
    used: Resources
    available: bool


def fits_inventory(demand: Resources, nodes: dict[str, Node]) -> bool:
    return any(all(v <= c for v, c in zip(demand, n.capacity)) for n in nodes.values())


def read_nodes(rows: list[dict], partition: str) -> dict[str, Node]:
    nodes = {}
    for row in rows:
        parts = row["partitions"]
        if partition not in (parts.split(",") if isinstance(parts, str) else parts):
            continue
        name = row["name"]
        if name in nodes:
            raise ValueError(f"duplicate node {name}")
        capacity = resources(tres(row["tres"]))
        if "gpu:" in (row.get("gres") or "") and not capacity[1]:
            raise ValueError(f"{name}: GPU capacity missing from TRES")
        effective = number(row.get("effective_cpus"))
        specialized = number(row.get("specialized_memory")) or 0
        capacity = (
            min(effective, capacity[0]) if effective is not None else capacity[0],
            capacity[1],
            capacity[2] - specialized,
        )
        states = set(row["state"])
        available = (
            bool(states)
            and states <= {"IDLE", "MIXED", "ALLOCATED"}
            and not (row.get("reservation") or row.get("gres_drained"))
        )
        if available:
            used_fields = tres(row["tres_used"] or "")
            for field, key in (("cpu", "alloc_cpus"), ("mem", "alloc_memory")):
                n = number(row[key])
                if n is None:
                    raise ValueError(f"{name}: no {key}")
                used_fields[field] = str(n)
            # Sites may expose GPU usage only in gres_used. Never interpret that as zero.
            if capacity[1] and not any(k.startswith("gres/gpu") for k in used_fields):
                gres_used = row.get("gres_used")
                if gres_used is None or re.search(r"gpu:(?:[^:,()]+:)?[1-9]\d*", gres_used):
                    raise ValueError(f"{name}: GPU allocation missing from TRES")
            used = resources(used_fields)
        else:
            used = capacity
        if any(u > c for u, c in zip(used, capacity)) or min(capacity) < 0:
            raise ValueError(f"{name}: allocation exceeds configured capacity")
        nodes[name] = Node(name, capacity, used, available)
    if not nodes:
        raise ValueError(f"no nodes reported for partition {partition}")
    return nodes


@dataclass(frozen=True)
class Candidate:
    id: int
    submitted: int
    demand: Resources
    seconds: int


def candidate(row: dict, now: int) -> Candidate:
    if (
        row.get("state_reason") not in {"None", "Priority", "Resources"}
        or row.get("hold")
        or not number(row.get("priority"))
        or (number(row.get("eligible_time")) or now + 1) > now
    ):
        raise ValueError("ineligible_or_unknown")
    if (
        number(row.get("node_count")) != 1
        or (number(row.get("max_nodes")) or 1) > 1
        or number(row.get("array_job_id"))
        or number(row.get("het_job_id"))
        or any(
            row.get(k)
            for k in (
                "required_nodes",
                "excluded_nodes",
                "features",
                "batch_features",
                "dependency",
                "resv_name",
                "licenses",
                "cluster_features",
                "tres_per_socket",
                "tres_per_job",
                "array_task_string",
            )
        )
    ):
        raise ValueError("unsupported_constraints")
    if set(row.get("shared") or []) - {"oversubscribe"}:
        raise ValueError("unsupported_sharing_constraint")
    fields = tres(row["tres_req_str"])
    if set(fields) - {"cpu", "mem", "gres/gpu", "node", "billing"}:
        raise ValueError("unsupported_tres")
    demand = resources(fields)
    # --cpus-per-task may populate TresPerTask even for ordinary CPU jobs.
    # The aggregate CPU request above already includes the task count.
    per_task = row.get("tres_per_task")
    if per_task:
        cpus = re.fullmatch(r"cpu[:=](\d+)", per_task)
        if not cpus or not 0 < int(cpus[1]) <= demand[0]:
            raise ValueError("unsupported_per_task_tres")
    per_node = row.get("tres_per_node")
    if per_node:
        gpu = re.fullmatch(r"gres/gpu[:=](\d+)", per_node)
        if not gpu or demand[1] not in (0, int(gpu[1])):
            raise ValueError("unsupported_per_node_tres")
        demand = (demand[0], int(gpu[1]), demand[2])
    minutes = number(row.get("time_limit"))
    submitted = number(row.get("submit_time"))
    job_id = number(row.get("job_id"))
    if not (minutes and submitted and submitted <= now and job_id and demand[0] and demand[2]):
        raise ValueError("missing_job_fields")
    return Candidate(job_id, submitted, demand, minutes * 60)


def queue(rows: list[dict], partition: str, now: int) -> tuple[list[Candidate], Counter]:
    pending, skipped = [], Counter()
    for row in rows:
        if row["job_state"] != ["PENDING"] or row["partition"] != partition:
            continue
        try:
            pending.append(candidate(row, now))
        except (ValueError, KeyError) as exc:
            skipped[str(exc)] += 1
    if len({j.id for j in pending}) != len(pending):
        raise ValueError("duplicate candidate job ID")
    return sorted(pending, key=lambda j: (j.submitted, j.id)), skipped
