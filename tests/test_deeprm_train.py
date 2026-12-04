import csv
import json

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from slurm_aware.deeprm.env import DeepRMEnv, EnvConfig  # noqa: E402
from slurm_aware.deeprm.generator import GeneratorConfig  # noqa: E402
from slurm_aware.deeprm.jobs import ClusterSpec  # noqa: E402
from slurm_aware.deeprm.policy import NetworkPolicy, PolicyNetwork, sample_actions  # noqa: E402
from slurm_aware.deeprm.train import (  # noqa: E402
    RolloutRunner,
    TrainConfig,
    accumulate_gradient,
    build_jobsets,
    discounted_returns,
    load_checkpoint,
    main,
    network_from_checkpoint,
    time_baseline,
    train,
)

SMALL_GEN = GeneratorConfig(cluster=ClusterSpec(("cpu", "gpu", "mem"), (5, 2, 5)),
                            horizon=10, max_duration=6)


def small_cfg(tmp_path, **overrides):
    values = dict(
        output=str(tmp_path / "run"),
        generator=SMALL_GEN.to_dict(),
        num_jobsets=4,
        val_jobsets=2,
        num_slots=3,
        backlog_size=6,
        lookahead=6,
        max_time=80,
        episodes_per_jobset=4,
        iterations=3,
        eval_every=2,
        checkpoint_every=2,
        workers=0,
    )
    values.update(overrides)
    return TrainConfig(**values)


def test_returns_and_padded_baseline():
    assert discounted_returns([-1, 0, -2], 1.0).tolist() == [-3, -2, -2]
    assert discounted_returns([-1, -1], 0.5).tolist() == [-1.5, -1]
    baseline = time_baseline([np.array([-4.0, -2.0, -1.0]), np.array([-2.0])])
    assert baseline.tolist() == [-3.0, -1.0, -0.5]  # ended episode counts as 0


def test_policy_shapes_and_sampling():
    net = PolicyNetwork(12, 4)
    assert [m.out_features for m in net.net if hasattr(m, "out_features")] == [20, 4]
    probs = np.array([[0.0, 1.0, 0.0], [0.5, 0.0, 0.5]])
    draws = sample_actions(np.repeat(probs, 500, axis=0), np.random.default_rng(0))
    assert set(draws[:500]) == {1} and set(draws[500:]) == {0, 2}
    with pytest.raises(ValueError):
        PolicyNetwork(4, 2, activation="gelu")


def test_gradient_step_favours_above_baseline_action():
    torch.manual_seed(0)
    net = PolicyNetwork(3, 2, hidden_sizes=())
    obs = np.ones(3, dtype=np.float32)
    extra = {"mean_slowdown": 1.0, "truncated": False}
    episodes = [
        {"obs": [obs], "actions": [1], "rewards": [-1.0], **extra},  # better than average
        {"obs": [obs], "actions": [0], "rewards": [-5.0], **extra},
    ]
    before = net.probabilities(obs[None])[0, 1]
    n, stats = accumulate_gradient(net, episodes, 1.0)
    assert n == 2 and stats["mean_return"] == -3.0
    # Analytic gradient of -sum (v - b) log pi for a linear softmax.
    p = torch.softmax(net(torch.from_numpy(obs[None])), -1)[0].detach().numpy()
    expected_bias_grad = -(2 * (np.eye(2)[1] - p) + -2 * (np.eye(2)[0] - p))
    assert net.net[0].bias.grad.numpy() == pytest.approx(expected_bias_grad, abs=1e-5)
    torch.optim.SGD(net.parameters(), lr=0.1).step()
    assert net.probabilities(obs[None])[0, 1] > before


@pytest.mark.parametrize("action_masking", [False, True])
def test_parallel_and_serial_gradients_match(tmp_path, action_masking):
    torch.manual_seed(0)
    cfg = small_cfg(tmp_path, action_masking=action_masking)
    jobsets = build_jobsets(cfg, "train", cfg.num_jobsets)
    env = DeepRMEnv(SMALL_GEN.cluster, EnvConfig(3, 6, 6, 80))
    state = PolicyNetwork(env.observation_size, env.n_actions).state_dict()
    with RolloutRunner(cfg, jobsets) as serial:
        g0, n0, s0 = serial.gradient(state, iteration=5)
    with RolloutRunner(TrainConfig(**{**cfg.__dict__, "workers": 2}), jobsets) as parallel:
        g1, n1, s1 = parallel.gradient(state, iteration=5)
    assert n0 == n1
    for serial_stats, parallel_stats in zip(s0, s1):
        # Workers use one torch thread; entropy can differ by float32 rounding.
        assert serial_stats["entropy_sum"] == pytest.approx(parallel_stats["entropy_sum"])
        assert {k: v for k, v in serial_stats.items() if k != "entropy_sum"} == {
            k: v for k, v in parallel_stats.items() if k != "entropy_sum"
        }
    # Compare the per-decision gradients consumed by the optimizer. Summation
    # order and worker thread counts can round large unnormalized sums differently.
    for a, b in zip(g0, g1):
        np.testing.assert_allclose(a / n0, b / n1, atol=1e-6, rtol=1e-5)


def test_train_logs_checkpoints_and_resumes(tmp_path):
    cfg = small_cfg(tmp_path)
    messages = []
    result = train(cfg, log=messages.append)
    assert any("wait p95" in message and "p99" in message and "cpu=" in message
               for message in messages)
    assert any("Validation reference: FIFO" in message and "wait p95" in message
               and "p99" in message and "cpu=" in message for message in messages)
    fifo_metrics = result["fifo_val_metrics"]
    assert fifo_metrics["p99_wait"] >= fifo_metrics["p95_wait"] >= 0
    assert all(0 <= u <= 1 for u in fifo_metrics["resource_utilization"].values())
    assert result["iterations"] == 3
    out = tmp_path / "run"
    state = load_checkpoint(out / "latest.pt")
    assert state["iteration"] == 2 and (out / "best.pt").exists()
    assert state["fifo_val_metrics"] == fifo_metrics
    assert state["train_config"]["action_masking"] is True
    # Simulate a checkpoint/log produced before the new metrics existed.
    with (out / "train_log.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        old_fields = [f for f in reader.fieldnames
                      if f not in ("p95_wait", "p99_wait", "resource_utilization")
                      and not f.startswith("fifo_val_")]
        old_rows = list(reader)
    with (out / "train_log.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=old_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(old_rows)
    train(small_cfg(tmp_path, iterations=5, action_masking=False),
          resume=out / "latest.pt", log=lambda *_: None)
    rows = list(csv.DictReader((out / "train_log.csv").open()))
    assert [int(r["iteration"]) for r in rows] == [0, 1, 2, 3, 4]
    assert all(float(r["mean_slowdown"]) >= 1 for r in rows)
    assert rows[0]["p95_wait"] == ""  # Unknown historical metrics stay blank.
    assert float(rows[-1]["p99_wait"]) >= float(rows[-1]["p95_wait"]) >= 0
    assert all(0 <= u <= 1 for u in json.loads(rows[-1]["resource_utilization"]).values())
    assert float(rows[-1]["fifo_val_slowdown"]) == fifo_metrics["mean_slowdown"]
    assert float(rows[-1]["fifo_val_p95_wait"]) == fifo_metrics["p95_wait"]
    assert float(rows[-1]["fifo_val_p99_wait"]) == fifo_metrics["p99_wait"]
    assert json.loads(rows[-1]["fifo_val_resource_utilization"]) == (
        fifo_metrics["resource_utilization"]
    )
    network, restored = network_from_checkpoint(load_checkpoint(out / "latest.pt"))
    assert restored.num_slots == 3 and restored.hidden_sizes == (20,)
    assert restored.action_masking is network.action_masking is True
    env = DeepRMEnv(SMALL_GEN.cluster, EnvConfig(3, 6, 6, 80))
    env.reset(build_jobsets(restored, "val", 1)[0])
    assert 0 <= NetworkPolicy(network)(env) < env.n_actions


def test_training_improves_on_small_problem(tmp_path):
    """REINFORCE should beat its random initialization on a small fixed problem."""
    cfg = small_cfg(tmp_path, iterations=40, lr=0.01, episodes_per_jobset=8, num_jobsets=6,
                    eval_every=100, train_loads=(1.0,))
    train(cfg, log=lambda *_: None)
    rows = list(csv.DictReader((tmp_path / "run" / "train_log.csv").open()))
    first = np.mean([float(r["mean_slowdown"]) for r in rows[:5]])
    last = np.mean([float(r["mean_slowdown"]) for r in rows[-5:]])
    assert last < first


def test_cli_rejects_generator_longer_than_lookahead(tmp_path, capsys):
    assert main(["--output", str(tmp_path / "x"), "--lookahead", "10", "--iterations", "1",
                 "--workers", "0"]) == 2
    assert "max_duration" in capsys.readouterr().err


def test_init_from_copies_weights_into_a_new_run(tmp_path):
    from dataclasses import replace

    from slurm_aware.deeprm.train import network_from_checkpoint

    base = small_cfg(tmp_path, iterations=1)
    train(base, log=lambda *_: None)
    source = tmp_path / "run" / "latest.pt"
    # lr 0: one iteration writes a checkpoint without moving the weights.
    tuned = replace(base, output=str(tmp_path / "tuned"), lr=0.0, init_from=str(source),
                    fairness_weight=0.1)
    messages = []
    train(tuned, log=messages.append)
    assert any("Initialized policy weights" in m for m in messages)
    old = network_from_checkpoint(load_checkpoint(source))[0].state_dict()
    new_state = load_checkpoint(tmp_path / "tuned" / "latest.pt")
    assert new_state["iteration"] == 0 and new_state["train_config"]["init_from"] == str(source)
    new = network_from_checkpoint(new_state)[0].state_dict()
    assert all(torch.equal(old[k], new[k]) for k in old)
    with pytest.raises(ValueError):
        train(replace(tuned, hidden_sizes=(7,), output=str(tmp_path / "bad")), log=lambda *_: None)
