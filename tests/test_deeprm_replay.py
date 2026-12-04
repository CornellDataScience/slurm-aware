import csv
import io
import json
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from slurm_aware.deeprm import replay  # noqa: E402
from slurm_aware.deeprm.adapter import AdapterPolicy  # noqa: E402
from slurm_aware.deeprm.history import Excluded, import_job, inventory, read_accounting  # noqa: E402
from slurm_aware.deeprm.train import TrainConfig, build_network, make_env  # noqa: E402

EXAMPLES = Path(__file__).resolve().parents[1] / "examples/slurm"
ACCOUNTING = EXAMPLES / "compute-accounting.psv"
NODES = EXAMPLES / "compute-snapshot.json"


@pytest.fixture
def policy():
    cfg = TrainConfig(num_slots=2, hidden_sizes=(4,))
    env = make_env(cfg)
    network = build_network(cfg, env)
    with torch.no_grad():
        for param in network.parameters():
            param.zero_()
        network.net[-1].bias.copy_(torch.tensor([0.0, 2.0, 1.0]))
    return AdapterPolicy(network, env.spec, env.config, True, "test")


@pytest.fixture
def nodes():
    return inventory(json.loads(NODES.read_text()), "compute")


def test_fixture_counts_and_hand_calculated_results(policy):
    report = replay.compare(ACCOUNTING.read_bytes(), NODES.read_bytes(), policy, "compute", 60)
    assert report["coverage"] == {
        "rows": 5,
        "included_jobs": 3,
        "excluded": {"array_heterogeneous_or_invalid_id": 1, "state_cancelled": 1},
    }
    assert report["observed_capacity_conflicts"] == []
    measured = report["observed_slurm"]
    assert measured["p95_wait_seconds"] == pytest.approx(100)
    assert measured["allocation_utilization"]["gpu"] == pytest.approx(5 / 6)
    t = report["window"]["first_eligible"]
    fifo, sjf = (report["simulated"][name] for name in ("fifo", "sjf"))
    assert report["simulated"]["deeprm"] == sjf
    assert [(s["node"], s["start"] - t) for s in fifo["schedule"]] == [
        ("worker-a", 0),
        ("worker-a", 120),
        ("worker-a", 120),
    ]
    assert sjf["schedule"][2] == {"job_id": 103, "start": t + 10, "end": t + 60, "node": "worker-b"}
    assert fifo["median_wait_seconds"] == 110
    assert sjf["median_wait_seconds"] == 0
    assert fifo["completed"] == sjf["completed"] == 3


def test_running_forecast_only_reveals_time_limit(monkeypatch, policy, nodes):
    with ACCOUNTING.open() as stream:
        jobs, _ = read_accounting(stream, nodes, "compute")
    capture = []
    choose = replay.select_slot

    def spy(strategy, model, available, running, pending, now, tick):
        if 101 in running:
            capture.append(running[101].copy())
        return choose(strategy, model, available, running, pending, now, tick)

    monkeypatch.setattr(replay, "select_slot", spy)
    replay.simulate(jobs, nodes, policy, "sjf", 60, jobs[102].end)
    assert capture
    for record in capture:
        assert record["end_time"] == jobs[101].eligible + 300
        assert record["end_time"] != jobs[101].end
        assert set(record) == {"end_time", "job_state", "job_id", "nodes", "tres_alloc_str"}


def test_sjf_uses_requested_minutes_and_slot_limit(policy, nodes):
    with ACCOUNTING.open() as stream:
        jobs, _ = read_accounting(stream, nodes, "compute")
    base = jobs[101]
    # All three jobs require the whole GPU node. The third is in the backlog.
    # The second has a shorter estimate but longer actual duration than the first.
    t = base.eligible
    jobs = {
        i: replace(base, request=replace(base.request, id=i, seconds=limit), end=t + duration)
        for i, limit, duration in [(1, 600, 3), (2, 180, 100), (3, 60, 1)]
    }
    schedule = replay.simulate(jobs, nodes, policy, "sjf", 60, t + 104)
    assert [(s.start - t, i) for i, s in schedule.items()] == [(0, 2), (100, 3), (101, 1)]


def test_censored_metrics_include_jobs_waiting_or_still_running(policy, nodes):
    with ACCOUNTING.open() as stream:
        jobs, _ = read_accounting(stream, nodes, "compute")
    t = jobs[101].eligible
    with torch.no_grad():
        policy.network.net[-1].bias[0] = 3
    started = replay.simulate(jobs, nodes, policy, "deeprm", 60, t + 180)
    assert started == {}
    result = replay.summarize(jobs, started, nodes, t, t + 180)
    assert result["median_wait_seconds"] == 170
    assert result["completed"] == 0 and result["pending"] == 3
    assert result["makespan_seconds"] is None
    partial = replay.simulate(jobs, nodes, policy, "fifo", 60, t + 60)
    result = replay.summarize(jobs, partial, nodes, t, t + 60)
    assert (result["completed"], result["running"], result["pending"]) == (0, 1, 2)
    assert result["schedule"][0]["end"] is None
    assert result["allocation_utilization"]["gpu"] == 1.0


@pytest.mark.parametrize(
    "fields,reason",
    [
        ({"JobID": "101.batch"}, "job_step"),
        ({"Partition": "other"}, "other_partition"),
        ({"ReqNodes": "2"}, "non_single_node"),
        ({"Constraints": "a100"}, "constraint_or_reservation"),
        ({"Reservation": "class"}, "constraint_or_reservation"),
        ({"Restarts": "1"}, "restarted_or_suspended"),
        ({"TimelimitRaw": "Partition_Limit"}, "missing_or_unlimited_time_limit"),
        ({"Eligible": "Unknown"}, "invalid_timing"),
        ({"ElapsedRaw": "0"}, "invalid_timing"),
        ({"ReqTRES": "cpu=1,mem=2G,gres/gpu:a100=1"}, "unsupported_tres"),
        ({"ReqTRES": "cpu=1"}, "invalid_tres"),
        ({"AllocTRES": "cpu=9,mem=1G"}, "allocation_differs_from_request"),
        ({"NodeList": "retired"}, "observed_placement_outside_inventory"),
    ],
)
def test_unrepresentable_rows_have_reasons(fields, reason, nodes):
    row = next(csv.DictReader(ACCOUNTING.read_text().splitlines(), delimiter="|"))
    with pytest.raises(Excluded, match=reason):
        import_job({**row, **fields}, nodes, "compute")


def test_duplicate_jobs_malformed_exports_and_no_coverage(nodes, policy):
    header, first, *_ = ACCOUNTING.read_text().splitlines()
    with pytest.raises(ValueError, match="duplicate replayable job ID"):
        read_accounting(io.StringIO("\n".join([header, first, first])), nodes, "compute")
    with pytest.raises(ValueError, match="field count"):
        read_accounting(io.StringIO(header + "\n101|compute\n"), nodes, "compute")
    with pytest.raises(ValueError, match="header"):
        read_accounting(io.StringIO("JobID|State\n"), nodes, "compute")
    report = replay.compare(header.encode(), NODES.read_bytes(), policy, "compute", 60)
    assert report["coverage"]["rows"] == 0 and not report["simulated"]


def test_inventory_uses_configured_capacity_and_checks_inconsistent_history(nodes):
    assert nodes["worker-a"].used == (0, 0, 0)
    with ACCOUNTING.open() as stream:
        jobs, _ = read_accounting(stream, nodes, "compute")
    jobs[102] = replace(jobs[102], start=jobs[101].start)
    assert replay.observed_capacity_conflicts(jobs, nodes) == ["worker-a"]


def test_completion_and_arrival_at_same_second_with_delayed_eligibility(nodes, policy):
    with ACCOUNTING.open() as stream:
        jobs, _ = read_accounting(stream, nodes, "compute")
    base = jobs[101]
    t = base.eligible
    # The held job is the oldest by submission but becomes eligible only at t+120.
    # At that instant the full GPU node is released and the held job enters slot 1.
    held = replace(
        base,
        request=replace(base.request, id=2, submitted=t - 5),
        eligible=t + 120,
        start=t + 120,
        end=t + 240,
    )
    waiting = replace(
        base, request=replace(base.request, id=3), eligible=t + 1, start=t + 240, end=t + 360
    )
    jobs = {101: base, 2: held, 3: waiting}
    schedule = replay.simulate(jobs, nodes, policy, "fifo", 60, t + 361)
    assert [(i, p.start - t) for i, p in schedule.items()] == [(101, 0), (2, 120), (3, 240)]
