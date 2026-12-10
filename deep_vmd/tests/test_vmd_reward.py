"""The reward hook of shac.py (SHAC._vmd_reward) on a real mineral actor, without a simulator.

    cd deep_vmd && python -m pytest tests/test_vmd_reward.py -q
"""

import types
from copy import deepcopy

import pytest
import torch

models = pytest.importorskip('mineral.agents.diffrl.models')
from mineral.agents.diffrl import vmd
from mineral.agents.diffrl.shac import SHAC


def make_agent(mode, tau=1.0, L=4.0, obs_dim=40, act_dim=8, n=16):
    torch.manual_seed(0)
    actor = models.Actor(
        obs_dim, act_dim, fixed_sigma=False,
        dist_kwargs=dict(dist_type='squashed_normal', minlogstd=-5.0, maxlogstd=2.0),
        mlp_kwargs=dict(units=[32, 32], norm_type='LayerNorm', act_type='SiLU'),
    )
    a = types.SimpleNamespace()
    a.vmd_mode, a.vmd_tau, a.vmd_L = mode, tau, L
    a.vmd_feature_slice = slice(-3, -1)
    a.vmd_target = vmd.GaussianMixture.ring(4, 3.0, 0.75)
    a.vmd_keys = torch.randn(2000, 2)
    a.vmd_h = 0.3
    a.vmd_feat_buf = torch.zeros(1, n, 2)
    a.vmd_ref_actor = deepcopy(actor).requires_grad_(False)
    a.vmd_ref_encoder = lambda x: x['obs']
    a.vmd_ref_rms = None
    return a, actor


def rollout_reward(agent, actor, obs):
    _, _, distr = actor(obs['obs'])
    actions = distr.rsample()
    logprob = distr.log_prob(actions).sum(-1)
    return SHAC._vmd_reward(agent, 0, obs, distr, actions, logprob)


def test_vmd_equals_direct_at_renewal_and_is_differentiable():
    obs = {'obs': torch.randn(16, 40, requires_grad=True)}
    direct, actor = make_agent('direct')
    mirror, _ = make_agent('vmd')
    torch.manual_seed(1)
    r_direct = rollout_reward(direct, actor, obs)
    torch.manual_seed(1)
    r_vmd = rollout_reward(mirror, actor, obs)
    # pi = pi_k at a renewal, so the mirror term vanishes and the two rewards coincide
    assert torch.allclose(r_direct, r_vmd, atol=1e-5)
    r_vmd.sum().backward()
    assert torch.isfinite(obs['obs'].grad).all()
    assert obs['obs'].grad[:, -3:-1].abs().sum() > 0  # the state part reaches the features
    assert all(torch.isfinite(p.grad).all() for p in actor.parameters() if p.grad is not None)


def test_vmd_penalizes_moving_away_from_the_reference():
    obs = {'obs': torch.randn(256, 40)}
    mirror, actor = make_agent('vmd', tau=1.0, L=4.0, n=256)
    with torch.no_grad():
        for p in actor.mu.parameters():
            p.add_(0.5)  # move pi away from pi_k
    direct, _ = make_agent('direct', n=256)
    torch.manual_seed(2)
    r_vmd = rollout_reward(mirror, actor, obs).mean()
    torch.manual_seed(2)
    r_direct = rollout_reward(direct, actor, obs).mean()
    # the difference is -(L - tau) * E log(pi / pi_k) = -(L - tau) * KL < 0
    assert r_vmd < r_direct


def test_log_ratio_refuses_a_stale_tanh_cache():
    # compute_actor_loss calls distr.entropy() after the reward hook; entropy() resamples and replaces the
    # cached pre-tanh sample, after which atanh(actions) would be NaN for saturated actions
    from mineral.nets.distributions import SquashedNormal

    mu = torch.full((4, 8), 6.0)
    d, ref = SquashedNormal(mu, torch.full_like(mu, 2.0)), SquashedNormal(mu + 0.1, torch.full_like(mu, 2.0))
    a = d.rsample()
    assert torch.isfinite(vmd.log_ratio(d, ref, a)).all()
    d.entropy()
    with pytest.raises(RuntimeError):
        vmd.log_ratio(d, ref, a)


def resumable(mode, actor, period=10):
    a, _ = make_agent(mode)
    a.actor, a.actor_encoder, a.obs_rms = actor, torch.nn.Identity(), None
    a.device, a.vmd_period, a.vmd_bandwidth = 'cpu', period, None
    a.vmd_keybuf = vmd.KeyBuffer(window=3, max_keys=100)
    return a


def test_checkpoint_round_trip_restores_the_mirror_step():
    _, actor = make_agent('vmd')
    src = resumable('vmd', actor)
    src.vmd_ref_encoder = torch.nn.Identity()
    for _ in range(4):
        src.vmd_keybuf.add(torch.randn(5, 2))
    with torch.no_grad():
        for p in actor.parameters():
            p.add_(0.3)  # the live actor has moved away from pi_k
    state = SHAC._vmd_state_dict(src)

    dst = resumable('vmd', deepcopy(actor))
    dst.vmd_keys, dst.vmd_ref_actor = None, None
    SHAC._vmd_load_state_dict(dst, state)
    assert torch.equal(dst.vmd_keys, src.vmd_keys) and dst.vmd_h == src.vmd_h
    assert len(dst.vmd_keybuf.chunks) == 3 and torch.equal(dst.vmd_keybuf.snapshot(), src.vmd_keybuf.snapshot())
    for p, q in zip(dst.vmd_ref_actor.parameters(), src.vmd_ref_actor.parameters()):
        assert torch.equal(p, q) and not p.requires_grad


@pytest.mark.parametrize('mode', ['direct', 'vmd'])
def test_resume_without_vmd_state_renews_mid_period(mode):
    _, actor = make_agent(mode)
    a = resumable(mode, actor)
    a.vmd_keybuf.add(torch.randn(50, 2))
    a.vmd_keys, a.vmd_ref_actor, a.vmd_ref_encoder, a.epoch = None, None, None, 7  # 7 % 10 != 0
    SHAC._vmd_outer_step(a)
    assert a.vmd_keys is not None and a.vmd_h > 0
    assert (a.vmd_ref_actor is not None) == (mode == 'vmd')
