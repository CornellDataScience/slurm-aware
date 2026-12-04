"""Recommend one pending Slurm job with a trained DeepRM image policy."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from slurm_aware.deeprm.backend import InProcessBackend
from slurm_aware.deeprm.env import EnvConfig, encode_observation
from slurm_aware.deeprm.jobs import ClusterSpec, Job
from slurm_aware.deeprm.policy import PolicyNetwork
from slurm_aware.deeprm.slurm_state import (
    Candidate,
    Node,
    Resources,
    capture,
    fits_inventory,
    number,
    queue,
    read_nodes,
    resources,
    tres,
)
from slurm_aware.deeprm.train import network_from_checkpoint


@dataclass
class AdapterPolicy:
    network: PolicyNetwork
    spec: ClusterSpec
    config: EnvConfig
    masked: bool
    digest: str

    @classmethod
    def load(cls, path: Path) -> AdapterPolicy:
        # Hash and load the same open file even if a trainer atomically replaces best.pt.
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            stream.seek(0)
            state = torch.load(stream, weights_only=True, map_location="cpu")
        version = state["version"]
        raw = dict(state["train_config"])
        masked = False
        if version == 2:
            # The observation experiment's image MLP has the same weights as v1.
            if raw.pop("observation") != "image":
                raise ValueError("adapter supports image checkpoints only")
            masked = raw.pop("action_masking")
            if type(masked) is not bool:
                raise ValueError("checkpoint has invalid action masking")
            raw.pop("workload_seed", None)
            raw.pop("wait_step", None)
        elif version != 1:
            raise ValueError(f"unsupported checkpoint version {version}")
        network, cfg = network_from_checkpoint({**state, "train_config": raw})
        spec = ClusterSpec.from_dict(state["generator"]["cluster"])
        if spec.resources != ("cpu", "gpu", "mem"):
            raise ValueError("expected checkpoint resources cpu, gpu, mem")
        return cls(
            network,
            spec,
            EnvConfig(cfg.num_slots, cfg.backlog_size, cfg.lookahead, cfg.max_time),
            masked,
            digest,
        )


def scaled(raw: Resources, total: Resources, spec: ClusterSpec) -> tuple[int, ...]:
    return tuple(
        (v * units + cap - 1) // cap if cap else 0
        for v, cap, units in zip(raw, total, spec.capacities)
    )


def cluster_canvas(
    nodes: dict[str, Node],
    jobs: list[dict],
    now: int,
    tick: int,
    spec: ClusterSpec,
    horizon: int,
    total: Resources,
) -> InProcessBackend:
    """Forecast observed allocations; only release usage attributable to a running job."""
    remaining = {name: list(node.used) for name, node in nodes.items()}
    bundles = []
    for row in sorted(jobs, key=lambda j: number(j.get("job_id")) or 0):
        if row["job_state"] != ["RUNNING"]:
            continue
        node = nodes.get(row.get("nodes"))
        end = number(row.get("end_time"))
        if node is None or not node.available or not end or end <= now:
            continue
        try:
            used = resources(tres(row["tres_alloc_str"]))
        except (ValueError, KeyError):
            continue  # Unattributed usage stays occupied to the end of the lookahead.
        left = remaining[node.name]
        if any(v > limit for v, limit in zip(used, left)):
            raise ValueError(f"inconsistent node/job allocations on {node.name}; refresh snapshot")
        remaining[node.name] = [limit - v for v, limit in zip(used, left)]
        bundles.append((min(horizon, (end - now + tick - 1) // tick), used))

    residual = tuple(map(sum, zip(*remaining.values())))
    bundles.append((horizon, residual))
    backend = InProcessBackend(spec, horizon)
    cumulative = (0, 0, 0)
    previous = (0, 0, 0)
    # Quantize cumulative usage to avoid rounding each small job up to a whole unit.
    for index, (duration, used) in enumerate(sorted(bundles, key=lambda b: -b[0])):
        cumulative = tuple(a + b for a, b in zip(cumulative, used))
        occupied = scaled(cumulative, total, spec)
        occupied = tuple(n if cap else u for n, cap, u in zip(occupied, total, spec.capacities))
        demand = tuple(n - p for n, p in zip(occupied, previous))
        if any(demand) and not backend.allocate(Job(index, 0, duration, demand), 0):
            raise ValueError("inconsistent projected resource usage")
        previous = occupied
    return backend


def recommend(policy: AdapterPolicy, snapshot: dict, partition: str, tick: int) -> dict:
    if not isinstance(snapshot, dict) or not all(
        isinstance(snapshot.get(key), list) and all(isinstance(row, dict) for row in snapshot[key])
        for key in ("nodes", "jobs")
    ):
        raise ValueError("expected a snapshot with nodes and jobs record lists")
    now = number(snapshot.get("captured_at"))
    if snapshot.get("version") != 1 or not now or tick < 1:
        raise ValueError("expected snapshot version 1, UNIX captured_at and positive tick seconds")
    jobs = snapshot["jobs"]
    nodes = read_nodes(snapshot["nodes"], partition)
    pending, skipped = queue(jobs, partition, now)
    supported = [j for j in pending if fits_inventory(j.demand, nodes)]
    if len(supported) < len(pending):
        skipped["exceeds_node_capacity"] += len(pending) - len(supported)
    obs, visible = decision_view(policy, nodes, jobs, supported, now, tick)
    return {
        **policy_choice(policy, obs, visible),
        "slots": visible,
        "backlog": max(0, len(supported) - policy.config.num_slots),
        "skipped": dict(skipped),
    }


def decision_view(
    policy: AdapterPolicy,
    nodes: dict[str, Node],
    running: list[dict],
    pending: list[Candidate],
    now: int,
    tick: int,
) -> tuple[np.ndarray, list[dict]]:
    """Encode a sorted, capacity-screened queue from live or simulated state."""
    spec, cfg = policy.spec, policy.config
    total = tuple(map(sum, zip(*(n.capacity for n in nodes.values()))))
    backend = cluster_canvas(nodes, running, now, tick, spec, cfg.lookahead, total)
    slots: list[Job | None] = []
    visible = []
    backlog = max(0, len(pending) - cfg.num_slots)
    for job in pending[: cfg.num_slots]:
        duration = min(cfg.lookahead, (job.seconds + tick - 1) // tick)
        model_job = Job(len(slots), 0, duration, scaled(job.demand, total, spec))
        slots.append(model_job)
        fitting_nodes = sorted(
            n.name
            for n in nodes.values()
            if n.available and all(v <= c - u for v, c, u in zip(job.demand, n.capacity, n.used))
        )
        visible.append(
            {
                "slot": len(slots),
                "job_id": job.id,
                "fits": bool(fitting_nodes) and backend.fits(model_job),
                "nodes_with_capacity": fitting_nodes,
            }
        )

    slots += [None] * (cfg.num_slots - len(slots))
    return encode_observation(spec, cfg, backend.canvas(), slots, backlog), visible


def policy_choice(policy: AdapterPolicy, obs: np.ndarray, visible: list[dict]) -> dict:
    valid = [True, *(slot["fits"] for slot in visible)]
    valid += [False] * (policy.config.num_slots + 1 - len(valid))
    with torch.inference_mode():
        logits = policy.network(torch.from_numpy(obs)[None, :])[0]
        if not torch.isfinite(logits).all():
            raise ValueError("policy emitted nonfinite scores")
        if policy.masked:
            logits = logits.masked_fill(~torch.tensor(valid), -torch.inf)
        action = int(logits.argmax())
    selected = visible[action - 1]["job_id"] if action and valid[action] else None
    reason = "policy_choice" if selected else ("policy_wait" if not action else "invalid_slot")
    if not visible:
        reason = "no_candidates"
    return {
        "job_id": selected,
        "decision": "prefer" if selected else "abstain",
        "reason": reason,
        "model_action": action,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--live", action="store_true", help="query the local Slurm controller")
    source.add_argument("--snapshot", type=Path, help="replay recorded JSON")
    parser.add_argument(
        "--save-snapshot", type=Path, help="save the live input for replay to a new file"
    )
    parser.add_argument("--partition", required=True)
    parser.add_argument(
        "--tick-seconds",
        type=int,
        required=True,
        help="wall-clock seconds represented by one model timestep",
    )
    parser.add_argument("--ttl-seconds", type=int, default=60)
    args = parser.parse_args(argv)
    if min(args.tick_seconds, args.ttl_seconds) < 1:
        parser.error("tick-seconds and ttl-seconds must be positive")
    if args.save_snapshot and not args.live:
        parser.error("--save-snapshot requires --live")
    try:
        policy = AdapterPolicy.load(args.checkpoint)
        snapshot = capture() if args.live else json.loads(args.snapshot.read_text())
        if args.save_snapshot:
            with args.save_snapshot.open("x") as stream:
                json.dump(snapshot, stream, indent=2)
                stream.write("\n")
        result = recommend(policy, snapshot, args.partition, args.tick_seconds)
        digest = hashlib.sha256(json.dumps(snapshot, sort_keys=True).encode()).hexdigest()
        expiry = snapshot["captured_at"] + args.ttl_seconds
        if args.live and not snapshot["captured_at"] <= time.time() < expiry:
            raise ValueError("Slurm snapshot expired during inference")
        print(
            json.dumps(
                {
                    "version": 1,
                    "source": "live" if args.live else "replay",
                    "partition": args.partition,
                    "snapshot_sha256": digest,
                    "captured_at": snapshot["captured_at"],
                    "expires_at": expiry,
                    "model_sha256": policy.digest,
                    "tick_seconds": args.tick_seconds,
                    **result,
                },
                allow_nan=False,
            )
        )
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.TimeoutExpired) as e:
        print(f"adapter error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
