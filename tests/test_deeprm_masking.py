from dataclasses import asdict

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

from slurm_aware.deeprm.env import DeepRMEnv, EnvConfig  # noqa: E402
from slurm_aware.deeprm.jobs import ClusterSpec, Job  # noqa: E402
from slurm_aware.deeprm.policy import (  # noqa: E402
    NetworkPolicy,
    PolicyNetwork,
    mask_logits,
    sample_actions,
)
from slurm_aware.deeprm.train import (  # noqa: E402
    CHECKPOINT_VERSION,
    TrainConfig,
    accumulate_gradient,
    collect_episodes,
    network_from_checkpoint,
    train,
)
from slurm_aware.deeprm.visualize import record_episode  # noqa: E402


def make_env():
    return DeepRMEnv(ClusterSpec(("cpu",), (2,)), EnvConfig(2, 2, 5, 20))


def test_mask_tracks_empty_blocked_and_refilled_slots():
    env = make_env()
    env.reset([])
    assert env.action_mask().dtype == np.bool_
    assert env.action_mask().tolist() == [True, False, False]
    env.reset([Job(0, 0, 2, (1,)), Job(1, 0, 3, (2,)), Job(2, 0, 1, (1,))])
    assert env.action_mask().tolist() == [True, True, True]
    env.step(1)
    assert env.slots[0].job_id == 2
    assert env.action_mask().tolist() == [True, True, False]
    env.step(1)
    assert env.action_mask().tolist() == [True, False, False]
    env.step(0)
    assert env.action_mask().tolist() == [True, False, False]
    env.step(0)
    assert env.action_mask().tolist() == [True, False, True]


def test_helper_normalization_validation_and_zero_draw():
    logits = torch.tensor([[0., 100., 0.], [1., 2., 3.]])
    mask = np.array([[True, False, True], [True, False, False]])
    probs = torch.softmax(mask_logits(logits, mask), -1)
    assert probs.tolist() == [[0.5, 0., 0.5], [1., 0., 0.]]
    assert probs.sum(-1).tolist() == [1., 1.]
    with pytest.raises(ValueError, match="shape"):
        mask_logits(logits, mask[0])
    with pytest.raises(ValueError, match="valid action"):
        mask_logits(logits, np.zeros((2, 3), dtype=bool))

    class ZeroRng:
        def random(self, shape):
            return np.zeros(shape)

    assert sample_actions(np.array([[0., 1., 0.]]), ZeroRng()).tolist() == [1]


@pytest.mark.parametrize("greedy", [False, True])
def test_policy_and_trace_use_same_masked_distribution(greedy):
    env = make_env()
    net = PolicyNetwork(env.observation_size, env.n_actions, hidden_sizes=(),
                        action_masking=True)
    with torch.no_grad():
        net.net[0].weight.zero_()
        net.net[0].bias.copy_(torch.tensor([0., 0., 100.]))
    jobs = [Job(0, 0, 2, (1,))]
    env.reset(jobs)
    policy = NetworkPolicy(net, greedy=greedy, seed=4)
    draws = [policy(env) for _ in range(200)]
    assert set(draws) <= {0, 1}
    if not greedy:
        assert set(draws) == {0, 1}  # NOP is selectable even when a job fits.
    trace = record_episode(env, policy, jobs, net)
    for step in trace["steps"]:
        assert step["probs"] == ([0.5, 0.5, 0.] if step["fitting"] else [1., 0., 0.])
        assert step["action"] in [0, *step["fitting"]]
    env.reset(jobs)
    env.step(1)
    assert [policy(env) for _ in range(20)] == [0] * 20


def test_masked_gradient_matches_analytic_example_and_nop_only_entropy():
    net = PolicyNetwork(1, 3, hidden_sizes=(), action_masking=True)
    with torch.no_grad():
        net.net[0].weight.zero_()
        net.net[0].bias.copy_(torch.tensor([0., 1., 9.]))
    obs = np.ones(1, dtype=np.float32)
    extra = {"obs": [obs, obs], "masks": [[True, True, False], [True, False, False]],
             "mean_slowdown": 1., "truncated": False}
    episodes = [
        {**extra, "actions": [1, 0], "rewards": [2., 0.]},
        {**extra, "actions": [0, 0], "rewards": [0., 0.]},
    ]
    n, stats = accumulate_gradient(net, episodes, 1.)
    assert n == 4
    # Advantages +1 and -1; their probability terms cancel, invalid logit has no gradient.
    assert net.net[0].bias.grad.tolist() == pytest.approx([1., -1., 0.])
    assert net.net[0].weight.grad[:, 0].tolist() == pytest.approx([1., -1., 0.])
    p = torch.softmax(torch.tensor([0., 1.]), -1)
    assert stats["entropy_sum"] == pytest.approx(float(-2 * (p * p.log()).sum()))
    assert all(torch.isfinite(param.grad).all() for param in net.parameters())


def test_rollouts_save_masks_before_step():
    env = make_env()
    net = PolicyNetwork(env.observation_size, env.n_actions, action_masking=True)
    jobs = [Job(0, 0, 2, (1,)), Job(1, 0, 3, (2,)), Job(2, 0, 1, (1,))]
    episode = collect_episodes(net, [env], jobs, np.random.default_rng(4))[0]
    env.reset(jobs)
    for action, mask in zip(episode["actions"], episode["masks"]):
        assert np.array_equal(mask, env.action_mask())
        assert mask[action]
        env.step(action)


def test_legacy_checkpoint_load_and_resume_remain_unmasked(tmp_path):
    from slurm_aware.deeprm.generator import GeneratorConfig
    from slurm_aware.deeprm.train import load_checkpoint, make_env

    gen = GeneratorConfig(horizon=2, max_duration=2)
    cfg = TrainConfig(output=str(tmp_path / "legacy"), generator=gen.to_dict(),
                      num_jobsets=1, val_jobsets=1, episodes_per_jobset=2,
                      iterations=1, workers=0, action_masking=False)
    train(cfg, log=lambda *_: None)
    checkpoint = load_checkpoint(tmp_path / "legacy" / "latest.pt")
    assert checkpoint["version"] == CHECKPOINT_VERSION == 2
    checkpoint["version"] = 1
    checkpoint.pop("training_kind")
    del checkpoint["train_config"]["action_masking"]
    path = tmp_path / "legacy.pt"
    torch.save(checkpoint, path)
    net, restored = network_from_checkpoint(load_checkpoint(path))
    assert net.action_masking is restored.action_masking is False
    assert checkpoint["version"] == 1
    env = make_env(restored)
    env.reset([])
    assert (net.probabilities(env.observation()[None])[0] > 0).all()
    train(TrainConfig(**{**asdict(cfg), "iterations": 2, "action_masking": True}),
          resume=path, log=lambda *_: None)
    assert load_checkpoint(tmp_path / "legacy" / "latest.pt")["train_config"][
        "action_masking"
    ] is False
