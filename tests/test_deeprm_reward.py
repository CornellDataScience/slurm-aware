import pytest

pytest.importorskip("numpy")

from slurm_aware.deeprm.env import DeepRMEnv, EnvConfig  # noqa: E402
from slurm_aware.deeprm.jobs import ClusterSpec, Job  # noqa: E402


def make_env():
    env = DeepRMEnv(
        ClusterSpec(("cpu",), (1,)),
        EnvConfig(num_slots=1, lookahead=5, max_time=100),
    )
    env.reset([Job(0, 0, 5, (1,)), Job(1, 0, 2, (1,)), Job(2, 0, 1, (1,))])
    return env


def test_exact_threshold_crossing_includes_slots_and_backlog():
    env = make_env()
    # Three waiting jobs, threshold at t=2, integrate (u-2)^2 / 4 to t=4.
    reward = env.multi_objective_reward(4, waiting_scale=2, fairness_threshold=1)
    assert reward == pytest.approx(-4 * (1 / 5 + 1 / 2 + 1) - 3 * (2 / 3))


def test_running_jobs_only_accrue_slowdown_and_scales_apply():
    env = make_env()
    assert env.step(1)[1] == 0  # Job 0 starts; jobs 1 and 2 keep waiting.
    reward = env.multi_objective_reward(
        3, waiting_scale=1, fairness_threshold=0,
        slowdown_weight=2, slowdown_scale=4,
        fairness_weight=3, fairness_scale=6,
    )
    assert reward == pytest.approx(-0.5 * 3 * 1.7 - 0.5 * 2 * 9)


def test_interval_splitting_preserves_cost():
    env = make_env()
    kwargs = {"waiting_scale": 2, "fairness_threshold": 1}
    whole = env.multi_objective_reward(4, **kwargs)
    first = env.multi_objective_reward(1, **kwargs)
    env.time = 1  # Same waiting set; split the event-free interval at t=1.
    assert first + env.multi_objective_reward(3, **kwargs) == pytest.approx(whole)


def test_zero_elapsed_and_disabled_fairness():
    env = make_env()
    assert env.multi_objective_reward(0) == 0
    assert env.multi_objective_reward(4) == pytest.approx(env.deeprm_baseline_reward(4))
    assert env.multi_objective_reward(4, fairness_weight=0) == pytest.approx(
        env.deeprm_baseline_reward(4)
    )


@pytest.mark.parametrize("parameter", [
    "elapsed", "slowdown_weight", "fairness_weight", "fairness_threshold",
    "slowdown_scale", "fairness_scale", "waiting_scale",
])
@pytest.mark.parametrize("value", [-1, float("nan"), float("inf")])
def test_invalid_reward_parameters(parameter, value):
    kwargs = {"elapsed": 1, parameter: value}
    with pytest.raises(ValueError):
        make_env().multi_objective_reward(**kwargs)


@pytest.mark.parametrize("parameter", ["slowdown_scale", "fairness_scale", "waiting_scale"])
def test_scales_must_be_positive(parameter):
    with pytest.raises(ValueError):
        make_env().multi_objective_reward(1, **{parameter: 0})


def test_step_uses_fairness_reward_only_when_weighted():
    jobs = [Job(0, 0, 30, (1,)), Job(1, 0, 1, (1,))]
    for weight in (0.0, 2.0):
        env = DeepRMEnv(ClusterSpec(("cpu",), (1,)),
                        EnvConfig(num_slots=2, lookahead=30, max_time=100, fairness_weight=weight))
        env.reset(jobs)
        env.step(1)  # job 0 runs for 30 steps; job 1 waits past the 20-step allowance
        expected = env.multi_objective_reward(30, fairness_weight=weight)
        _, reward, *_ = env.step(0)
        assert reward == pytest.approx(expected)
        assert (reward < -30 * (1 / 30 + 1)) == (weight > 0)
    with pytest.raises(ValueError):
        EnvConfig(fairness_weight=-1)
