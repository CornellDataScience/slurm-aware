import csv
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from slurm_aware.deeprm.baselines import SJF  # noqa: E402
from slurm_aware.deeprm.evaluate import main as evaluate_main  # noqa: E402
from slurm_aware.deeprm.generator import GeneratorConfig  # noqa: E402
from slurm_aware.deeprm.imitate import (  # noqa: E402
    ImitationConfig,
    collect_demonstrations,
    decision_tensors,
    imitate,
    main,
    supervised_pass,
)
from slurm_aware.deeprm.jobs import ClusterSpec, Job  # noqa: E402
from slurm_aware.deeprm.train import (  # noqa: E402
    TrainConfig,
    build_jobsets,
    build_network,
    load_checkpoint,
    make_env,
    network_from_checkpoint,
    train,
    validate_initialization,
)
from slurm_aware.deeprm.visualize import main as visualize_main  # noqa: E402


def config(tmp_path, **overrides):
    cfg = TrainConfig(
        output=str(tmp_path / "imitation"), seed=7,
        generator=GeneratorConfig(
            cluster=ClusterSpec(("cpu", "gpu", "mem"), (5, 2, 5)),
            horizon=10, max_duration=6,
        ).to_dict(),
        num_jobsets=4, val_jobsets=2, num_slots=3, backlog_size=6,
        lookahead=6, max_time=80, episodes_per_jobset=2,
        iterations=1, workers=0,
    )
    return replace(cfg, **overrides)


def test_demonstrations_replay_teacher_and_copy_states(tmp_path):
    env = make_env(config(tmp_path))
    jobs = [Job(0, 1, 2, (1, 0, 1)), Job(1, 1, 2, (1, 0, 1)),
            Job(2, 1, 3, (5, 0, 1))]
    data = collect_demonstrations(env, [jobs])
    again = collect_demonstrations(env, [jobs])
    for key in data:
        np.testing.assert_array_equal(data[key], again[key])
    assert data["actions"][:3].tolist() == [0, 1, 2]
    observation, _ = env.reset(jobs)
    times = []
    for observation_copy, mask, action in zip(
        data["observations"], data["masks"], data["actions"]
    ):
        np.testing.assert_array_equal(observation_copy, observation)
        np.testing.assert_array_equal(mask, env.action_mask())
        assert mask[action] and action == SJF()(env)
        times.append(env.time)
        observation, *_ = env.step(int(action))
    assert times[1] == times[2] == 1
    assert env.done
    selected = decision_tensors(data, "train")
    assert len(selected[2]) == int((data["masks"].sum(axis=1) > 1).sum())


def test_empty_or_forced_only_data_rejected(tmp_path):
    env = make_env(config(tmp_path))
    data = collect_demonstrations(env, [[]])
    with pytest.raises(ValueError, match="No non-forced decisions in val"):
        decision_tensors(data, "val")
    data = collect_demonstrations(env, [[Job(0, 0, 1, (1, 0, 1))]])
    forced = data["masks"].sum(axis=1) == 1
    data = {key: value[forced] for key, value in data.items()}
    with pytest.raises(ValueError, match="No non-forced decisions in train"):
        decision_tensors(data, "train")


@pytest.mark.parametrize("action_masking", [False, True])
def test_supervised_learning_and_validation_do_not_update(tmp_path, action_masking):
    cfg = config(tmp_path, action_masking=action_masking)
    torch.manual_seed(3)
    network = build_network(cfg, make_env(cfg))
    data = collect_demonstrations(make_env(cfg), build_jobsets(cfg, "train", 4))
    tensors = decision_tensors(data, "train")
    before = supervised_pass(network, tensors, 256)
    optimizer = torch.optim.Adam(network.parameters(), lr=0.01)
    rng = np.random.default_rng(0)
    for _ in range(20):
        supervised_pass(network, tensors, 256, optimizer=optimizer, rng=rng)
    weights = {key: value.clone() for key, value in network.state_dict().items()}
    after = supervised_pass(network, tensors, 256)
    assert after["loss"] < before["loss"]
    assert after["agreement"] > before["agreement"]
    for key, value in network.state_dict().items():
        assert torch.equal(value, weights[key])


@pytest.fixture
def imitation_run(tmp_path):
    cfg = config(tmp_path)
    result = imitate(cfg, ImitationConfig(epochs=2), log=lambda *_: None)
    return cfg, result, tmp_path / "imitation" / "best.pt"


def test_imitation_artifacts_and_deterministic_splits(imitation_run, tmp_path):
    cfg, result, path = imitation_run
    state = load_checkpoint(path)
    assert state["training_kind"] == "imitation"
    assert result["counts"]["train"]["non_forced"] > 0
    assert "training_seconds" in state["imitation_metadata"]
    network, restored = network_from_checkpoint(state)
    assert restored == cfg and network.action_masking
    assert build_jobsets(cfg, "train", 1) != build_jobsets(cfg, "val", 1)
    rows = list(csv.DictReader((path.parent / "imitation_log.csv").open()))
    assert len(rows) == 2 and float(rows[-1]["val_loss"]) > 0
    other = replace(cfg, output=str(tmp_path / "repeat"))
    imitate(other, ImitationConfig(epochs=2), log=lambda *_: None)
    repeated = load_checkpoint(tmp_path / "repeat" / "best.pt")
    for key, value in state["policy"].items():
        assert torch.equal(value, repeated["policy"][key])


def test_initialization_and_initial_checkpoint_resume(imitation_run, tmp_path, monkeypatch):
    cfg, _, path = imitation_run
    original = path.read_bytes()
    fresh = replace(cfg, output=str(tmp_path / "rl"), iterations=0, seed=99)
    train(fresh, init_from=path, log=lambda *_: None)
    initial = load_checkpoint(tmp_path / "rl" / "best.pt")
    source = load_checkpoint(path)
    assert initial["iteration"] == -1 and initial["elapsed"] == 0
    assert initial["optimizer"]["state"] == {}
    assert initial["initialization"]["training_kind"] == "imitation"
    for key, value in initial["policy"].items():
        assert torch.equal(value, source["policy"][key])
    monkeypatch.setattr("slurm_aware.deeprm.train.greedy_slowdown", lambda *a: 1e9)
    train(replace(fresh, iterations=1), resume=tmp_path / "rl" / "latest.pt",
          log=lambda *_: None)
    assert load_checkpoint(tmp_path / "rl" / "latest.pt")["iteration"] == 0
    assert load_checkpoint(tmp_path / "rl" / "best.pt")["iteration"] == -1
    assert path.read_bytes() == original
    train(replace(fresh, output=str(tmp_path / "rl2")),
          init_from=tmp_path / "rl" / "latest.pt", log=lambda *_: None)


@pytest.mark.parametrize("field,value", [
    ("hidden_sizes", (32,)), ("activation", "tanh"), ("num_slots", 4),
    ("backlog_size", 7), ("lookahead", 7), ("action_masking", False),
])
def test_incompatible_initialization(imitation_run, field, value):
    cfg, _, path = imitation_run
    with pytest.raises(ValueError, match=field):
        validate_initialization(replace(cfg, **{field: value}), load_checkpoint(path))


def test_resource_compatibility_and_invalid_modes(imitation_run, tmp_path):
    cfg, _, path = imitation_run
    gen = GeneratorConfig.from_dict(cfg.generator)
    changed = replace(gen, cluster=ClusterSpec(("cpu", "gpu", "mem"), (4, 2, 6)))
    with pytest.raises(ValueError, match="resource"):
        validate_initialization(replace(cfg, generator=changed.to_dict()), load_checkpoint(path))
    with pytest.raises(ValueError, match="different output"):
        train(cfg, init_from=path)
    with pytest.raises(ValueError, match="mutually exclusive"):
        train(cfg, init_from=path, resume=path)
    with pytest.raises(ValueError, match="use --init-from"):
        train(replace(cfg, output=str(tmp_path / "bad")), resume=path)
    legacy = load_checkpoint(path)
    legacy["version"] = 1
    legacy.pop("training_kind")
    torch.save(legacy, tmp_path / "legacy.pt")
    network_from_checkpoint(load_checkpoint(tmp_path / "legacy.pt"))


def test_cli_end_to_end(tmp_path):
    teacher_dir = tmp_path / "teacher"
    assert main(["--output", str(teacher_dir), "--num-jobsets", "2", "--val-jobsets", "1",
                 "--epochs", "1"]) == 0
    checkpoint = teacher_dir / "best.pt"
    assert evaluate_main(["--checkpoint", str(checkpoint), "--jobsets", "1", "--loads", "0.7",
                          "--no-plots", "--output", str(tmp_path / "teacher-eval")]) == 0
    assert visualize_main(["--checkpoint", str(checkpoint), "--output",
                           str(tmp_path / "teacher.html")]) == 0
    from slurm_aware.deeprm.train import main as train_main

    rl_dir = tmp_path / "rl"
    assert train_main(["--init-from", str(checkpoint), "--output", str(rl_dir),
                       "--num-jobsets", "2", "--val-jobsets", "1", "--iterations", "1",
                       "--episodes-per-jobset", "2", "--workers", "0"]) == 0
    assert evaluate_main(["--checkpoint", str(rl_dir / "best.pt"), "--jobsets", "1",
                          "--loads", "0.7", "--no-plots", "--output",
                          str(tmp_path / "rl-eval")]) == 0


def test_invalid_imitation_settings(tmp_path, capsys):
    assert main(["--output", str(tmp_path), "--epochs", "0"]) == 2
    assert "epochs" in capsys.readouterr().err
