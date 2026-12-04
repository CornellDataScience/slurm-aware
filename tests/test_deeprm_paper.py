import numpy as np
import pytest

from slurm_aware.deeprm.env import VOID, DeepRMEnv, EnvConfig
from slurm_aware.deeprm.generator import (
    GeneratorConfig,
    JobTraceGenerator,
    paper_generator_config,
)
from slurm_aware.deeprm.jobs import ClusterSpec, Job

SPEC = ClusterSpec(("cpu", "mem"), (4, 4))
PAPER = dict(clock="step", placement="earliest", drop_overflow=True)


def make_env(**overrides):
    config = dict(num_slots=2, backlog_size=1, lookahead=6, max_time=50, **PAPER)
    config.update(overrides)
    return DeepRMEnv(SPEC, EnvConfig(**config), track_decisions=True)


def test_paper_workload_matches_original_distribution():
    gen = JobTraceGenerator(paper_generator_config(1.0))
    jobs = [j for js in gen.split("test", 300, 0) for j in js]
    durations = np.array([j.duration for j in jobs])
    demand = np.array([j.demand for j in jobs])
    assert set(durations) <= {1, 2, 3, 10, 11, 12, 13, 14, 15}
    assert (durations <= 3).mean() == pytest.approx(0.8, abs=0.02)
    # One dominant resource in [5, 10], the other in [1, 2].
    assert np.all(np.sort(demand, axis=1)[:, 1] >= 5) and np.all(demand.min(axis=1) <= 2)
    assert {j.job_type for j in jobs} == {"short", "long"}
    for js in gen.split("test", 50, 1):  # Bernoulli: at most one arrival per timestep
        arrivals = [j.arrival for j in js]
        assert len(arrivals) == len(set(arrivals))
    assert gen.max_load == pytest.approx(1.845, abs=0.03)
    with pytest.raises(ValueError):
        gen.with_load(1.95).jobset(0)
    assert GeneratorConfig.from_dict(paper_generator_config().to_dict()) == paper_generator_config()


def test_old_generator_configs_load_with_typed_workload():
    data = GeneratorConfig().to_dict()
    del data["workload"], data["arrival_process"]
    config = GeneratorConfig.from_dict(data)
    assert config.workload == "typed" and config.arrival_process == "poisson"


def test_step_clock_advances_one_timestep_per_wait():
    env = make_env()
    env.reset([Job(0, 0, 2, (1, 1)), Job(1, 5, 1, (1, 1))])
    env.step(VOID)
    assert env.time == 1  # the event clock would jump to t = 5
    _, reward, *_ = env.step(VOID)
    assert env.time == 2 and reward == pytest.approx(-1 / 2)


def test_earliest_placement_reserves_a_later_start():
    env = make_env()
    env.reset([Job(0, 0, 3, (4, 1)), Job(1, 0, 2, (2, 1))])
    env.step(1)  # job 0 takes every CPU for t = 0..2
    assert env.fitting_slots() == [] and env.placeable_slots() == [2]
    assert env.action_mask().tolist() == [True, False, True]
    env.step(2)  # job 1 does not fit now, so it is reserved at the first free offset
    assert env.records[1].start == 3 and env.time == 0
    while not env.done:
        env.step(VOID)
    assert env.records[1].finish == 5


def test_start_now_placement_treats_a_later_fit_as_waiting():
    env = make_env(placement="now")
    env.reset([Job(0, 0, 3, (4, 1)), Job(1, 0, 2, (2, 1))])
    env.step(1)
    assert env.action_mask().tolist() == [True, False, False]
    env.step(2)
    assert env.records[1].start is None and env.time == 1


def test_full_backlog_drops_arrivals():
    env = make_env()
    jobs = [Job(i, 0, 1, (1, 1)) for i in range(5)]  # 2 slots + 1 backlog place
    env.reset(jobs)
    assert len(env.dropped) == 2 and sorted(env.records) == [0, 1, 2]
    assert env._info()["dropped"] == 2
    unbounded = make_env(drop_overflow=False)
    unbounded.reset(jobs)
    assert not unbounded.dropped and len(unbounded.backlog) == 3


def test_train_cli_paper_preset(tmp_path):
    torch = pytest.importorskip("torch")
    from slurm_aware.deeprm.train import main

    out = tmp_path / "run"
    args = ["--paper", "--output", str(out), "--iterations", "1", "--num-jobsets", "2",
            "--val-jobsets", "1", "--episodes-per-jobset", "2", "--eval-every", "1",
            "--workers", "0"]
    assert main(args) == 0
    cfg = torch.load(out / "latest.pt", weights_only=True)["train_config"]
    assert (cfg["num_slots"], cfg["clock"], cfg["placement"]) == (5, "step", "earliest")
    assert cfg["drop_overflow"] and not cfg["action_masking"]
    assert cfg["generator"]["workload"] == "paper"
    assert main(["--paper", "--generator-config", "x.json"]) == 2
