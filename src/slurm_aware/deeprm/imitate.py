"""Train a standalone policy to imitate shortest-job-first demonstrations."""

from __future__ import annotations

import argparse
import csv
import functools
import json
import math
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.nn import functional as F

from slurm_aware.deeprm.baselines import SJF
from slurm_aware.deeprm.env import run_episode, summarize_scheduling_metrics
from slurm_aware.deeprm.generator import GeneratorConfig
from slurm_aware.deeprm.policy import NetworkPolicy, mask_logits
from slurm_aware.deeprm.train import (
    CHECKPOINT_VERSION,
    TrainConfig,
    _save,
    build_jobsets,
    build_network,
    generator_config,
    make_env,
)


@dataclass
class ImitationConfig:
    epochs: int = 30
    batch_size: int = 256
    lr: float = 1e-3


def collect_demonstrations(env, jobsets) -> dict[str, np.ndarray]:
    """Copy every pre-action state, including forced waits and zero-time starts."""
    observations, masks, actions = [], [], []
    teacher = SJF()
    for jobs in jobsets:
        observation, _ = env.reset(jobs)
        while not env.done:
            observations.append(observation.copy())
            masks.append(env.action_mask().copy())
            action = teacher(env)
            actions.append(action)
            observation, *_ = env.step(action)
    return {
        "observations": np.asarray(observations, dtype=np.float32).reshape(
            -1, env.observation_size
        ),
        "masks": np.asarray(masks, dtype=bool).reshape(-1, env.n_actions),
        "actions": np.asarray(actions, dtype=np.int64),
    }


def decision_tensors(data: dict, split: str) -> tuple[torch.Tensor, ...]:
    selected = data["masks"].sum(axis=1) > 1
    if not selected.any():
        raise ValueError(f"No non-forced decisions in {split} demonstrations.")
    return tuple(torch.from_numpy(data[key][selected])
                 for key in ("observations", "masks", "actions"))


def supervised_pass(network, tensors, batch_size, *, optimizer=None, rng=None) -> dict:
    """Mean loss and agreement over non-forced decisions; validation never updates weights."""
    observations, masks, actions = tensors
    indices = (rng.permutation(len(actions)) if optimizer is not None
               else np.arange(len(actions)))
    loss_sum, correct = 0.0, 0
    network.train(optimizer is not None)
    with torch.set_grad_enabled(optimizer is not None):
        for begin in range(0, len(indices), batch_size):
            batch = indices[begin:begin + batch_size]
            logits = network(observations[batch])
            if network.action_masking:
                logits = mask_logits(logits, masks[batch])
            loss = F.cross_entropy(logits, actions[batch])
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            loss_sum += float(loss.detach()) * len(batch)
            correct += int((logits.argmax(dim=-1) == actions[batch]).sum())
    return {"loss": loss_sum / len(actions), "agreement": correct / len(actions)}


def scheduling_metrics(env, policy, jobsets) -> dict:
    episodes = [run_episode(env, policy, jobs) for jobs in jobsets]
    slowdowns = [s for episode in episodes for s in episode["slowdowns"]]
    return {
        "mean_slowdown": float(np.mean(slowdowns)) if slowdowns else 0.0,
        **summarize_scheduling_metrics(episodes, env.spec),
        "truncated_episodes": sum(e["truncated"] for e in episodes),
    }


def imitate(
    cfg: TrainConfig,
    settings: ImitationConfig | None = None,
    log=functools.partial(print, flush=True),
) -> dict:
    settings = settings or ImitationConfig()
    if settings.epochs < 1 or settings.batch_size < 1:
        raise ValueError("epochs and batch_size must be positive.")
    if not math.isfinite(settings.lr) or settings.lr <= 0:
        raise ValueError("Imitation learning rate must be finite and positive.")
    if cfg.num_jobsets < 1 or cfg.val_jobsets < 1 or not cfg.train_loads:
        raise ValueError("Need training/validation jobsets and at least one load.")
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    env = make_env(cfg)
    network = build_network(cfg, env)
    optimizer = torch.optim.Adam(network.parameters(), lr=settings.lr)
    began = time.monotonic()
    train_sets = build_jobsets(cfg, "train", cfg.num_jobsets)
    val_sets = build_jobsets(cfg, "val", cfg.val_jobsets)
    datasets = {
        "train": collect_demonstrations(env, train_sets),
        "val": collect_demonstrations(env, val_sets),
    }
    tensors = {split: decision_tensors(data, split) for split, data in datasets.items()}
    metadata = {
        "teacher": "sjf",
        "settings": asdict(settings),
        "counts": {
            split: {"total": len(data["actions"]),
                    "non_forced": len(tensors[split][2]),
                    "forced": len(data["actions"]) - len(tensors[split][2])}
            for split, data in datasets.items()
        },
        "collection_seconds": time.monotonic() - began,
    }
    sjf_metrics = scheduling_metrics(env, SJF(), val_sets)
    log(f"Demonstrations: {metadata['counts']} | SJF validation: {sjf_metrics}")
    output = Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    best = (math.inf, math.inf)
    fields = ("epoch", "train_loss", "val_loss", "val_agreement", "val_slowdown",
              "p95_wait", "p99_wait", "resource_utilization", "truncated_episodes",
              "epoch_seconds", "training_seconds")
    training_began = time.monotonic()
    with (output / "imitation_log.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for epoch in range(settings.epochs):
            epoch_began = time.monotonic()
            training = supervised_pass(network, tensors["train"], settings.batch_size,
                                       optimizer=optimizer, rng=rng)
            validation = supervised_pass(network, tensors["val"], settings.batch_size)
            metrics = scheduling_metrics(env, NetworkPolicy(network), val_sets)
            metadata["training_seconds"] = time.monotonic() - training_began
            score = (metrics["mean_slowdown"], validation["loss"])
            improved = score < best
            best = min(best, score)
            row = {
                "epoch": epoch, "train_loss": training["loss"],
                "val_loss": validation["loss"], "val_agreement": validation["agreement"],
                "val_slowdown": metrics["mean_slowdown"], "p95_wait": metrics["p95_wait"],
                "p99_wait": metrics["p99_wait"],
                "resource_utilization": json.dumps(metrics["resource_utilization"]),
                "truncated_episodes": metrics["truncated_episodes"],
                "epoch_seconds": time.monotonic() - epoch_began,
                "training_seconds": metadata["training_seconds"],
            }
            writer.writerow(row)
            stream.flush()
            log(f"epoch {epoch} | train loss {training['loss']:.4f} "
                f"val loss {validation['loss']:.4f} agreement {validation['agreement']:.1%} "
                f"| validation {metrics}")
            checkpoint = {
                "version": CHECKPOINT_VERSION, "training_kind": "imitation",
                "train_config": asdict(cfg), "generator": generator_config(cfg).to_dict(),
                "policy": network.state_dict(), "epoch": epoch,
                "validation": {**metrics, **validation}, "imitation_metadata": metadata,
                "best_val_slowdown": best[0], "sjf_val_slowdown": sjf_metrics["mean_slowdown"],
                "sjf_val_metrics": sjf_metrics,
            }
            _save(output / "latest.pt", checkpoint)
            if improved:
                _save(output / "best.pt", checkpoint)
    summary = {"train_config": asdict(cfg), "imitation_metadata": metadata,
               "sjf_val_metrics": sjf_metrics, "best_val_slowdown": best[0]}
    (output / "imitation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return {"output": str(output), "best_val_slowdown": best[0], **metadata}


def main(argv: Sequence[str] | None = None) -> int:
    defaults = TrainConfig(output="artifacts/deeprm/sjf-imitation")
    settings = ImitationConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=defaults.output)
    parser.add_argument("--generator-config", help="GeneratorConfig JSON")
    parser.add_argument("--regime", choices=("steady", "bursty", "diurnal"))
    for name in ("seed", "num_jobsets", "val_jobsets", "num_slots", "backlog_size",
                 "lookahead", "max_time"):
        parser.add_argument("--" + name.replace("_", "-"), type=int,
                            default=getattr(defaults, name))
    parser.add_argument("--train-loads", type=float, nargs="+", default=defaults.train_loads)
    parser.add_argument("--hidden-sizes", type=int, nargs="+", default=defaults.hidden_sizes)
    parser.add_argument("--activation", choices=("relu", "tanh"), default=defaults.activation)
    parser.add_argument("--action-masking", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--epochs", type=int, default=settings.epochs)
    parser.add_argument("--batch-size", type=int, default=settings.batch_size)
    parser.add_argument("--lr", type=float, default=settings.lr)
    args = vars(parser.parse_args(argv))
    try:
        settings = ImitationConfig(**{key: args.pop(key) for key in ("epochs", "batch_size", "lr")})
        path, regime = args.pop("generator_config"), args.pop("regime")
        generator = GeneratorConfig.from_dict(json.loads(Path(path).read_text())) if path else None
        if regime:
            generator = generator or GeneratorConfig()
            generator = replace(generator, arrival=replace(generator.arrival, regime=regime))
        args["generator"] = generator.to_dict() if generator else None
        for key in ("train_loads", "hidden_sizes"):
            args[key] = tuple(args[key])
        result = imitate(TrainConfig(**args), settings)
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
