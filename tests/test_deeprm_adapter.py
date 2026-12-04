import json
import subprocess
from dataclasses import asdict
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from slurm_aware.deeprm import adapter, slurm_state  # noqa: E402
from slurm_aware.deeprm.jobs import Job  # noqa: E402
from slurm_aware.deeprm.train import (  # noqa: E402
    TrainConfig,
    build_network,
    generator_config,
    make_env,
)

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/slurm/compute-snapshot.json"


@pytest.fixture
def snapshot():
    return json.loads(EXAMPLE.read_text())


def checkpoint(path, version, masked=True):
    cfg = TrainConfig(num_slots=2, hidden_sizes=(4,))
    net = build_network(cfg, make_env(cfg))
    with torch.no_grad():
        for param in net.parameters():
            param.zero_()
        # Always prefer slot 1, then slot 2, then WAIT.
        net.net[-1].bias.copy_(torch.tensor([0.0, 2.0, 1.0]))
    raw = asdict(cfg)
    if version == 2:
        raw.update(observation="image", action_masking=masked, wait_step=1, workload_seed=None)
    torch.save(
        {
            "version": version,
            "train_config": raw,
            "policy": net.state_dict(),
            "generator": generator_config(cfg).to_dict(),
        },
        path,
    )
    return path


@pytest.mark.parametrize(
    "version,masked,decision,job_id",
    [
        (1, False, "abstain", None),
        (2, True, "prefer", 4102),
        (2, False, "abstain", None),
    ],
)
def test_replay_respects_checkpoint_action_semantics(
    tmp_path, version, masked, decision, job_id, capsys
):
    path = checkpoint(tmp_path / "weights", version, masked)
    assert (
        adapter.main(
            [
                "--snapshot",
                str(EXAMPLE),
                "--tick-seconds",
                "60",
                "--partition",
                "compute",
                "--checkpoint",
                str(path),
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert (result["decision"], result["job_id"]) == (decision, job_id)
    assert result["source"] == "replay" and result["backlog"] == 1
    assert result["slots"] == [
        {"slot": 1, "job_id": 4101, "fits": False, "nodes_with_capacity": []},
        {"slot": 2, "job_id": 4102, "fits": True, "nodes_with_capacity": ["worker-a", "worker-b"]},
    ]


def test_live_reader_cli_and_expiry(tmp_path, snapshot, monkeypatch, capsys):
    path = checkpoint(tmp_path / "v2.pt", 2)
    calls = []

    def slurm(command, **kw):
        calls.append(command)
        key = "nodes" if command[0] == "scontrol" else "jobs"
        rows = [dict(r, command="private data") for r in snapshot[key]]
        return subprocess.CompletedProcess(command, 0, json.dumps({key: rows, "errors": []}), "")

    monkeypatch.setattr(slurm_state.subprocess, "run", slurm)
    now = snapshot["captured_at"]
    monkeypatch.setattr(adapter.time, "time", lambda: now)
    record = tmp_path / "capture.json"
    args = ["--checkpoint", str(path), "--live", "--partition", "compute", "--tick-seconds", "60"]
    assert adapter.main(args + ["--save-snapshot", str(record)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["source"] == "live" and result["job_id"] == 4102
    assert json.loads(record.read_text()) == snapshot
    assert calls == [
        ["scontrol", "--json", "show", "nodes"],
        ["squeue", "--local", "--all", "--json"],
    ]
    clock = iter((now, now + 61))
    monkeypatch.setattr(adapter.time, "time", lambda: next(clock))
    assert adapter.main(args) == 2
    output = capsys.readouterr()
    assert not output.out and "expired" in output.err


def test_controller_error_is_not_an_empty_queue(monkeypatch):
    def error(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 0, '{"nodes": [], "errors": ["denied"]}', "")

    monkeypatch.setattr(slurm_state.subprocess, "run", error)
    with pytest.raises(ValueError, match="errors"):
        slurm_state.capture()


def test_eligibility_filter_and_wait(tmp_path, snapshot):
    policy = adapter.AdapterPolicy.load(checkpoint(tmp_path / "v2.pt", 2))
    snapshot["jobs"][1]["hold"] = True
    snapshot["jobs"][2]["tres_per_node"] = "gres/gpu:a100:1"
    snapshot["jobs"][3]["dependency"] = "afterok:123"
    result = adapter.recommend(policy, snapshot, "compute", 60)
    assert result["job_id"] is None and result["slots"] == []
    assert sum(result["skipped"].values()) == 3
    del snapshot["jobs"][3]["dependency"]
    with torch.no_grad():
        policy.network.net[-1].bias[0] = 5.0
    result = adapter.recommend(policy, snapshot, "compute", 60)
    assert result["reason"] == "policy_wait" and result["slots"][0]["fits"]


def test_projection_matches_simulator_for_known_end_and_preserves_unattributed_usage(snapshot):
    env = make_env(TrainConfig())
    nodes = slurm_state.read_nodes(snapshot["nodes"], "compute")
    total = (16, 2, 65536)
    job = snapshot["jobs"][0]
    now = snapshot["captured_at"]
    backend = adapter.cluster_canvas(nodes, [job], now, 60, env.spec, 20, total)
    # 4 CPU / 16 * 10 rounds up to 3. One of two GPUs is 2 model units.
    assert env.backend.allocate(Job(0, 0, 4, (3, 2, 1)), 0)
    for live, sim in zip(backend.canvas(), env.backend.canvas()):
        assert (live == sim).all()
    # Hidden jobs still count toward node allocation for the entire horizon.
    unknown = adapter.cluster_canvas(nodes, [], now, 60, env.spec, 20, total)
    assert unknown.available().tolist() == [[7, 2, 15]] * 20
    job["tres_alloc_str"] = "cpu=8,mem=4G,gres/gpu=1"
    with pytest.raises(ValueError, match="inconsistent"):
        adapter.cluster_canvas(nodes, [job], now, 60, env.spec, 20, total)


def test_unsupported_encoder_rejected(tmp_path):
    path = checkpoint(tmp_path / "weights", 2)
    state = torch.load(path, weights_only=True)
    state["train_config"]["observation"] = "job_features"
    torch.save(state, path)
    with pytest.raises(ValueError, match="image"):
        adapter.AdapterPolicy.load(path)


def test_replay_cli_with_checkpoint(tmp_path, capsys):
    from slurm_aware.deeprm import replay

    path = checkpoint(tmp_path / "v2.pt", 2)
    args = [
        "--accounting",
        str(EXAMPLE.with_name("compute-accounting.psv")),
        "--nodes",
        str(EXAMPLE),
        "--checkpoint",
        str(path),
        "--partition",
        "compute",
        "--tick-seconds",
        "60",
    ]
    assert replay.main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["simulated"]["deeprm"]["completed"] == 3
    assert result["model_sha256"] == adapter.AdapterPolicy.load(path).digest
