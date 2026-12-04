"""DeepRM scheduling environment with Gym-style `reset()` / `step()` (no gym dependency).

State: one image per resource for the cluster (rows = units, columns = the next T
timesteps, cells shaded by the occupying job), one image per resource for each of
the first M waiting jobs (its demand over its duration), and a backlog count
encoded as `backlog_size` cells, saturating when the queue exceeds that size.
By default the backlog itself is unbounded and no jobs are dropped. All observations are
flattened into one float32 vector.

`EnvConfig(observation="features")` swaps the images for the same information as
numbers (see `feature_layout`): per slot [present, demand / capacity per resource,
duration / T], then free capacity / capacity for each of the next T timesteps and
resource, then the saturated backlog fraction. Every value lies in [0, 1].

Actions: 0 = void (NOP); 1..M = schedule the job in that slot. A valid schedule
returns reward 0 and freezes time, so several jobs can start at one timestamp.
Void, an empty slot or a job that does not fit advances to the next arrival or
completion (capped at max_time). All events at that time are processed together,
with completions before arrivals. If no events remain but jobs are waiting,
NOP advances to max_time and truncates the episode.

Reward on a time-advancing step: -elapsed * sum(1 / duration) over every job in
the system (running, in a slot, or backlogged) during the interval being left. A job then
contributes exactly (finish - arrival) / duration over its life, so with gamma = 1
the episode return is minus the total slowdown of all jobs in a completed episode.

The episode terminates once all arrivals have happened and the system is empty,
and is truncated at `max_time` timesteps.

Paper mode (`clock="step"`, `placement="earliest"`, `drop_overflow=True`) restores
three rules of the original DeepRM code that the defaults change: waiting advances
time by exactly one timestep; a scheduled job is reserved at the earliest offset in
the window where it fits (it may start later than now), so any job that fits
somewhere in the window is a valid action; and an arrival that finds every slot and
`backlog_size` backlog places full is dropped (it leaves `records`; see `dropped`).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count
from math import isfinite
from typing import Callable, Sequence

import numpy as np

from slurm_aware.deeprm.backend import ClusterBackend, InProcessBackend
from slurm_aware.deeprm.jobs import ClusterSpec, Job, check_jobset

VOID = 0
OBSERVATIONS = ("image", "features")
CLOCKS = ("event", "step")  # jump to the next arrival/completion, or one timestep (paper)
PLACEMENTS = ("now", "earliest")  # start now only, or earliest fit in the window (paper)
_COMPLETION, _ARRIVAL = 0, 1  # completions sort before arrivals at the same time
Policy = Callable[["DeepRMEnv"], int]  # any scheduler: observe the env, return an action


@dataclass(frozen=True)
class EnvConfig:
    num_slots: int = 10  # M
    backlog_size: int = 60  # observation cells, not a queue capacity
    lookahead: int = 20  # T: image width, and the longest placeable job
    max_time: int = 500  # truncation cap in timesteps (arrivals end at the generator horizon)
    observation: str = "image"  # "image" (paper) or "features" (numbers per job)
    clock: str = "event"  # "step" = the paper's one timestep per wait
    placement: str = "now"  # "earliest" = the paper's earliest fit in the window
    drop_overflow: bool = False  # True = the paper's bounded backlog, overflow dropped
    # Weight of the excessive-wait cost in multi_objective_reward; 0 = slowdown only.
    fairness_weight: float = 0.0

    def __post_init__(self) -> None:
        if min(self.num_slots, self.lookahead, self.max_time) < 1 or self.backlog_size < 0:
            raise ValueError("num_slots, lookahead and max_time must be >= 1; backlog >= 0.")
        if self.observation not in OBSERVATIONS:
            raise ValueError(f"observation must be one of {OBSERVATIONS}.")
        if self.clock not in CLOCKS:
            raise ValueError(f"clock must be one of {CLOCKS}.")
        if self.placement not in PLACEMENTS:
            raise ValueError(f"placement must be one of {PLACEMENTS}.")
        if not isfinite(self.fairness_weight) or self.fairness_weight < 0:
            raise ValueError("fairness_weight must be finite and >= 0.")


@dataclass(frozen=True)
class FeatureLayout:
    """Shape of a "features" observation: slots x per-job features, then cluster, backlog."""

    num_slots: int
    n_resources: int
    lookahead: int

    @property
    def job_features(self) -> int:
        return self.n_resources + 2  # present flag, demand per resource, duration

    @property
    def jobs_size(self) -> int:
        return self.num_slots * self.job_features

    @property
    def cluster_size(self) -> int:
        return self.lookahead * self.n_resources

    @property
    def size(self) -> int:
        return self.jobs_size + self.cluster_size + 1


def feature_layout(spec: ClusterSpec, config: EnvConfig) -> FeatureLayout:
    return FeatureLayout(config.num_slots, spec.n_resources, config.lookahead)


@dataclass
class JobRecord:
    job: Job
    start: int | None = None
    finish: int | None = None

    @property
    def slowdown(self) -> float | None:
        if self.finish is None:
            return None
        return (self.finish - self.job.arrival) / self.job.duration


    
class DeepRMEnv:
    def __init__(
        self,
        spec: ClusterSpec = ClusterSpec(),
        config: EnvConfig = EnvConfig(),
        backend: ClusterBackend | None = None,
        *,
        track_decisions: bool = False,
    ) -> None:
        self.spec, self.config = spec, config
        self.backend = backend or InProcessBackend(spec, config.lookahead)
        if self.backend.spec != spec or self.backend.horizon != config.lookahead:
            raise ValueError("Backend spec/horizon must match the environment's.")
        self.track_decisions = track_decisions
        self.n_actions = config.num_slots + 1
        self._image_size = sum(spec.capacities) * config.lookahead
        self.layout = feature_layout(spec, config)
        self.observation_size = (
            self.layout.size
            if config.observation == "features"
            else (1 + config.num_slots) * self._image_size + config.backlog_size
        )
        self.jobs: list[Job] = []
        self.done = True
        self.truncated = False

    # -- Gym-style API -------------------------------------------------------------
    def deeprm_baseline_reward(self, elapsed): 
        return -elapsed * sum(1.0 / j.duration for j in self.jobs_in_system())

    def response_time(self, elapsed):
        return -sum(elapsed for j in self.jobs_in_system())

    def multi_objective_reward(
        self,
        elapsed: float,
        *,
        slowdown_weight: float = 1.0,
        fairness_weight: float = 1.0,
        slowdown_scale: float = 1.0,
        fairness_scale: float = 1.0,
        waiting_scale: float = 10.0,
        fairness_threshold: float = 2.0,
    ) -> float:
        """Negative weighted slowdown and excessive-wait costs for the next interval.

        Call before advancing time, over an interval with no interior events.
        All arrived, unfinished jobs accrue slowdown cost. Only waiting jobs
        (including backlog) accrue fairness cost, at rate
        ``max(0, wait / waiting_scale - fairness_threshold) ** 2``.
        Integrate that rate exactly, including threshold crossings.

        Defaults allow 20 timesteps of waiting before the aging penalty begins;
        weights and fixed positive cost scales are experimental tuning values.
        Utilization remains an evaluation metric; see docs/reward-design-proposal.md.
        step() uses it when EnvConfig.fairness_weight > 0.
        """
        nonnegative = (elapsed, slowdown_weight, fairness_weight, fairness_threshold)
        positive = (slowdown_scale, fairness_scale, waiting_scale)
        if any(not isfinite(value) or value < 0 for value in nonnegative):
            raise ValueError("Elapsed time, weights and threshold must be finite and >= 0.")
        if any(not isfinite(value) or value <= 0 for value in positive):
            raise ValueError("Reward scales and waiting_scale must be finite and > 0.")

        # Integrate squared excess waiting time: (b^3 - a^3) / (3 * scale^2).
        # Factor the cube difference to avoid subtracting nearly equal cubes.
        fairness_cost = 0.0
        waiting = [job for job in self.slots if job is not None] + list(self.backlog)
        for job in waiting:
            excess = self.time - job.arrival - fairness_threshold * waiting_scale
            start = max(0.0, excess)
            end = max(0.0, excess + elapsed)
            active_elapsed = elapsed if excess >= 0 else end
            fairness_cost += (
                active_elapsed * (end * end + end * start + start * start)
                / (3.0 * waiting_scale**2)
            )

        return (
            slowdown_weight * self.deeprm_baseline_reward(elapsed) / slowdown_scale
            - fairness_weight * fairness_cost / fairness_scale
        )

    def reset(self, jobs: Sequence[Job] | None = None) -> tuple[np.ndarray, dict]:
        """Start an episode on `jobs` (or replay the previous jobset)."""
        if jobs is not None:
            check_jobset(jobs, self.spec)
            if any(job.duration > self.config.lookahead for job in jobs):
                raise ValueError("Job durations must not exceed the lookahead T.")
            self.jobs = sorted(jobs, key=lambda job: (job.arrival, job.job_id))
        self.backend.reset()
        self.time = 0
        self.slots: list[Job | None] = [None] * self.config.num_slots
        self.backlog: deque[Job] = deque()
        self.records = {job.job_id: JobRecord(job) for job in self.jobs}
        self.dropped: list[Job] = []
        self.decisions: list[dict] = []
        self._events: list[tuple[int, int, int, int]] = []
        self._event_sequence = count()
        for job in self.jobs:
            self._push_event(job.arrival, _ARRIVAL, job.job_id)
        self._process_events()
        self.done = self._finished()
        self.truncated = False
        return self.observation(), self._info()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        if self.done:
            raise RuntimeError("Episode is over; call reset().")
        if not 0 <= action < self.n_actions:
            raise ValueError(f"Action must be in [0, {self.n_actions}).")
        job = self.slots[action - 1] if action != VOID else None
        offset = self._offset(job) if job is not None else None
        if offset is not None and self.backend.allocate(job, self.time, offset):
            start = self.time + offset
            self.records[job.job_id].start = start
            self._push_event(start + job.duration, _COMPLETION, job.job_id)
            self.slots[action - 1] = self.backlog.popleft() if self.backlog else None
            if self.track_decisions:
                self._log_decision(action, scheduled=job)
            return self.observation(), 0.0, False, False, self._info(scheduled=job)

        if self.track_decisions:
            self._log_decision(action, scheduled=None)
        if self.config.clock == "step":
            next_time = min(self.time + 1, self.config.max_time)
        else:
            next_time = min(
                self._events[0][0] if self._events else self.config.max_time,
                self.config.max_time,
            )
        elapsed = next_time - self.time
        weight = self.config.fairness_weight
        reward = (
            self.multi_objective_reward(elapsed, fairness_weight=weight)
            if weight > 0 else self.deeprm_baseline_reward(elapsed)
        )
        self.backend.advance_to(next_time)
        self.time = next_time
        self._process_events()
        terminated = self._finished()
        truncated = not terminated and self.time >= self.config.max_time
        self.done, self.truncated = terminated or truncated, truncated
        return self.observation(), reward, terminated, truncated, self._info()

    # -- State -----------------------------------------------------------------------

    def observation(self) -> np.ndarray:
        if self.config.observation == "features":
            return self._feature_observation()
        cfg, T = self.config, self.config.lookahead
        obs = np.zeros(self.observation_size, dtype=np.float32)
        offset = 0
        for image in self.backend.canvas():
            obs[offset : offset + image.size] = image.ravel()
            offset += image.size
        for job in self.slots:
            for units, capacity in zip(job.demand if job else (), self.spec.capacities):
                image = obs[offset : offset + capacity * T].reshape(capacity, T)
                image[:units, : job.duration] = 1.0
                offset += capacity * T
            if job is None:
                offset += self._image_size
        obs[offset : offset + min(len(self.backlog), cfg.backlog_size)] = 1.0
        return obs

    def _feature_observation(self) -> np.ndarray:
        layout, caps = self.layout, np.array(self.spec.capacities, dtype=np.float32)
        jobs = np.zeros((layout.num_slots, layout.job_features), dtype=np.float32)
        for m, job in enumerate(self.slots):
            if job is not None:
                jobs[m, 0] = 1.0
                jobs[m, 1:-1] = np.array(job.demand) / caps
                jobs[m, -1] = job.duration / self.config.lookahead
        cluster = self.backend.available() / caps
        size = self.config.backlog_size
        backlog = min(len(self.backlog), size) / size if size else 0.0
        return np.concatenate([jobs.ravel(), cluster.ravel(), [backlog]]).astype(np.float32)

    def image_shapes(self) -> list[tuple[str, int, int]]:
        """(name, rows, cols) of each image in observation order, for reshaping/plots."""
        T = self.config.lookahead
        dims = list(zip(self.spec.resources, self.spec.capacities))
        prefixes = ["cluster"] + [f"slot{m + 1}" for m in range(self.config.num_slots)]
        return [(f"{prefix}/{r}", c, T) for prefix in prefixes for r, c in dims]

    def jobs_in_system(self) -> list[Job]:
        waiting = [job for job in self.slots if job is not None]
        return self.backend.running() + waiting + list(self.backlog)

    def fitting_slots(self) -> list[int]:
        """Actions (1..M) whose job could start now."""
        return [
            m + 1
            for m, job in enumerate(self.slots)
            if job is not None and self.backend.fits(job)
        ]

    def placeable_slots(self) -> list[int]:
        """Actions (1..M) that would schedule a job: it fits now, or, with
        placement="earliest", anywhere in the window."""
        if self.config.placement == "now":
            return self.fitting_slots()
        return [
            m + 1
            for m, job in enumerate(self.slots)
            if job is not None and self.backend.earliest_offset(job) is not None
        ]

    def action_mask(self) -> np.ndarray:
        """Valid policy actions: NOP always, plus visible jobs that can be scheduled."""
        mask = np.zeros(self.n_actions, dtype=bool)
        mask[[VOID, *self.placeable_slots()]] = True
        return mask

    def slowdowns(self, include_unfinished: bool = False) -> list[float]:
        """Admitted jobs' slowdowns; unfinished ones optionally as (now - arrival) / duration,
        a lower bound, so truncated episodes are not flattered by leaving them out."""
        values = []
        for record in self.records.values():
            if record.slowdown is not None:
                values.append(record.slowdown)
            elif include_unfinished and record.job.arrival <= self.time:
                values.append((self.time - record.job.arrival) / record.job.duration)
        return values

    def scheduling_metrics(self) -> dict:
        """Wait samples and resource-unit time over [0, time], including partial runs.

        Unstarted, arrived jobs contribute their wait so far (a lower bound).
        Jobs that have not arrived are excluded. Running jobs contribute only
        the resource time actually used before the episode ends.
        """
        waits = []
        usage = np.zeros(self.spec.n_resources)
        for record in self.records.values():
            if record.job.arrival > self.time:
                continue
            start = record.start
            waits.append((self.time if start is None else start) - record.job.arrival)
            if start is not None:
                runtime = max(0, min(record.job.duration, self.time - start))
                usage += np.asarray(record.job.demand) * runtime
        return {"wait_times": waits, "resource_usage": usage.tolist(), "timesteps": self.time}

    # -- Internals -------------------------------------------------------------------

    def _offset(self, job: Job) -> int | None:
        if self.config.placement == "now":
            return 0
        return self.backend.earliest_offset(job)

    def _push_event(self, time: int, kind: int, job_id: int) -> None:
        heappush(self._events, (time, kind, next(self._event_sequence), job_id))

    def _process_events(self) -> None:
        while self._events and self._events[0][0] == self.time:
            time, kind, _, job_id = heappop(self._events)
            record = self.records[job_id]
            if kind == _COMPLETION:
                record.finish = time
            elif None in self.slots:
                self.slots[self.slots.index(None)] = record.job
            elif self.config.drop_overflow and len(self.backlog) >= self.config.backlog_size:
                self.dropped.append(record.job)
                del self.records[job_id]
            else:
                self.backlog.append(record.job)

    def _finished(self) -> bool:
        return not self._events and not self.jobs_in_system()

    def _log_decision(self, action: int, scheduled: Job | None) -> None:
        fitting = self.fitting_slots() if scheduled is None else []
        self.decisions.append(
            {
                "time": self.time,
                "action": action,
                "scheduled": scheduled.job_id if scheduled else None,
                # Time advanced although a visible job could have started.
                "withheld": [self.slots[a - 1].job_id for a in fitting],
                "waiting": [job.job_id for job in self.slots if job is not None]
                + [job.job_id for job in self.backlog],
            }
        )

    def _info(self, scheduled: Job | None = None) -> dict:
        return {
            "time": self.time,
            "scheduled": scheduled.job_id if scheduled else None,
            "backlog": len(self.backlog),
            "dropped": len(self.dropped),
        }


def run_episode(env: DeepRMEnv, policy: Policy, jobs: Sequence[Job] | None = None) -> dict:
    """Play one episode; return its return, slowdowns and per-job records."""
    env.reset(jobs)
    total, steps = 0.0, 0
    truncated = False
    while not env.done:
        _, reward, _, truncated, _ = env.step(policy(env))
        total += reward
        steps += 1
    slowdowns = env.slowdowns(include_unfinished=True)
    return {
        "return": total,
        "decisions": steps,
        "timesteps": env.time,
        "truncated": truncated,
        "mean_slowdown": float(np.mean(slowdowns)) if slowdowns else 0.0,
        "slowdowns": slowdowns,
        "unfinished": sum(r.finish is None for r in env.records.values()),
        "dropped": len(env.dropped),
        **env.scheduling_metrics(),
    }


def summarize_scheduling_metrics(samples: Sequence[dict], spec: ClusterSpec) -> dict:
    """Pool job waits and weight resource utilization by episode duration."""
    waits = [wait for sample in samples for wait in sample["wait_times"]]
    timesteps = sum(sample["timesteps"] for sample in samples)
    usage = np.zeros(spec.n_resources)
    for sample in samples:
        usage += sample["resource_usage"]
    return {
        "p95_wait": float(np.percentile(waits, 95)) if waits else 0.0,
        "p99_wait": float(np.percentile(waits, 99)) if waits else 0.0,
        "resource_utilization": {
            resource: float(used / (capacity * timesteps)) if timesteps else 0.0
            for resource, capacity, used in zip(spec.resources, spec.capacities, usage)
        },
    }
