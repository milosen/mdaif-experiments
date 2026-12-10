"""The bonus hook of shac.py (SHAC._vmd_bonus) on a real mineral actor, without a simulator.

    cd deep_vmd && python -m pytest tests/test_vmd_reward.py -q
"""

import types
from copy import deepcopy

import pytest
import torch
from omegaconf import OmegaConf

models = pytest.importorskip('mineral.agents.diffrl.models')
from mineral.agents.diffrl import vmd
from mineral.agents.diffrl.shac import SHAC


def make_agent(mode, w=0.5, L=4.0, target=False, obs_dim=40, act_dim=8, n=16, mirror_in='reward'):
    torch.manual_seed(0)
    actor = models.Actor(
        obs_dim, act_dim, fixed_sigma=False,
        dist_kwargs=dict(dist_type='squashed_normal', minlogstd=-5.0, maxlogstd=2.0),
        mlp_kwargs=dict(units=[32, 32], norm_type='LayerNorm', act_type='SiLU'),
    )
    a = types.SimpleNamespace()
    a.vmd_mode, a.vmd_w, a.vmd_L, a.vmd_mirror_in = mode, w, L, mirror_in
    a.vmd_feature_slice = slice(-3, -1)
    a.vmd_target = vmd.GaussianMixture.ring(4, 3.0, 0.75) if target else None
    a.vmd_keys = torch.randn(2000, 2)
    a.vmd_h = 0.3
    a.vmd_keybuf = vmd.EpisodeKeyBuffer(horizon=10, num_envs=n, dim=2, max_keys=100)
    a.episode_lengths = torch.zeros(n, dtype=torch.long)
    a.vmd_kl_sum, a.vmd_kl_count = 0.0, 0
    a.epoch, a.vmd_mirror_warmup = 0, 0
    a._vmd_mirror_active = types.MethodType(SHAC._vmd_mirror_active, a)
    a.vmd_ref_actor = deepcopy(actor).requires_grad_(False)
    a.vmd_ref_encoder = lambda x: x['obs']
    a.vmd_ref_rms = None
    return a, actor


def rollout_parts(agent, actor, obs):
    _, _, distr = actor(obs['obs'])
    actions = distr.rsample()
    return SHAC._vmd_bonus(agent, 0, obs, distr, actions)


def rollout_bonus(agent, actor, obs):
    """What the actor's return gets: the reward part plus the mirror part (0 unless mirror_in == 'entropy')."""
    bonus, mirror = rollout_parts(agent, actor, obs)
    return bonus + mirror


@pytest.mark.parametrize('target', [False, True])
def test_vmd_equals_direct_at_renewal_and_is_differentiable(target):
    obs = {'obs': torch.randn(16, 40, requires_grad=True)}
    direct, actor = make_agent('direct', target=target)
    mirror, _ = make_agent('vmd', target=target)
    torch.manual_seed(1)
    b_direct = rollout_bonus(direct, actor, obs)
    torch.manual_seed(1)
    b_vmd = rollout_bonus(mirror, actor, obs)
    # pi = pi_k at a renewal, so the mirror term vanishes and the two bonuses coincide
    assert torch.allclose(b_direct, b_vmd, atol=1e-5)
    b_vmd.sum().backward()
    assert torch.isfinite(obs['obs'].grad).all()
    assert obs['obs'].grad[:, -3:-1].abs().sum() > 0  # the state part reaches the features
    assert all(torch.isfinite(p.grad).all() for p in actor.parameters() if p.grad is not None)


def test_state_bonus_is_minus_w_log_density_and_favours_rare_states():
    agent, actor = make_agent('direct', w=0.5, n=2)
    obs = torch.zeros(2, 40)
    obs[1, -3:-1] = torch.tensor([2.5, 0.0])  # far out in the tail of the keys
    b = rollout_bonus(agent, actor, {'obs': obs})
    expected = -0.5 * vmd.kde_log_density(obs[:, -3:-1], agent.vmd_keys, agent.vmd_h)
    assert torch.allclose(b, expected) and b[1] > b[0]
    assert torch.equal(agent.vmd_keybuf.feats[0, :2], obs[:, -3:-1])  # written at episode step 0


def test_vmd_penalizes_moving_away_from_the_reference():
    obs = {'obs': torch.randn(256, 40)}
    mirror, actor = make_agent('vmd', n=256)
    with torch.no_grad():
        for p in actor.mu.parameters():
            p.add_(0.5)  # move pi away from pi_k
    direct, _ = make_agent('direct', n=256)
    torch.manual_seed(2)
    b_vmd = rollout_bonus(mirror, actor, obs).mean()
    torch.manual_seed(2)
    b_direct = rollout_bonus(direct, actor, obs).mean()
    # the difference is -L * E log(pi / pi_k) = -L * KL < 0
    assert b_vmd < b_direct


def test_mirror_in_entropy_moves_the_mirror_term_out_of_the_reward():
    obs = {'obs': torch.randn(64, 40)}
    in_reward, actor = make_agent('vmd', n=64)
    in_actor, _ = make_agent('vmd', n=64, mirror_in='entropy')
    with torch.no_grad():
        for p in actor.mu.parameters():
            p.add_(0.5)
    torch.manual_seed(3)
    b_reward, m_reward = rollout_parts(in_reward, actor, obs)
    torch.manual_seed(3)
    b_actor, m_actor = rollout_parts(in_actor, actor, obs)
    assert m_reward == 0.0  # all in the reward, which the critic learns
    assert torch.allclose(b_actor + m_actor, b_reward, atol=1e-5)  # the actor sees the same total
    assert m_actor.mean() < 0  # -L * KL(pi || pi_k) with pi moved away from pi_k
    m_actor.sum().backward()  # the mirror part is differentiable in the actor
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in actor.parameters())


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


def resumable(mode, actor, period=10, n=4):
    a, _ = make_agent(mode, n=n)
    a.actor, a.actor_encoder, a.obs_rms = actor, torch.nn.Identity(), None
    a.device, a.vmd_period, a.vmd_bandwidth = 'cpu', period, None
    a.vmd_kl_target, a.vmd_L_range, a.vmd_last_kl, a.vmd_floor = None, (1e-3, 1e3), None, None
    a.max_episode_length = 10
    for name in ('_vmd_floor_update', '_vmd_floor_value', '_vmd_collect_keys'):
        setattr(a, name, types.MethodType(getattr(SHAC, name), a))
    return a


def fill(buf):
    for t in range(buf.feats.shape[0]):
        buf.write(torch.full((buf.feats.shape[1],), t), torch.randn(buf.feats.shape[1], 2))


def test_checkpoint_round_trip_restores_the_mirror_step():
    _, actor = make_agent('vmd')
    src = resumable('vmd', actor)
    src.vmd_ref_encoder = torch.nn.Identity()
    src.vmd_L, src.vmd_last_kl = 2.0, 0.07
    fill(src.vmd_keybuf)
    with torch.no_grad():
        for p in actor.parameters():
            p.add_(0.3)  # the live actor has moved away from pi_k
    state = SHAC._vmd_state_dict(src)

    dst = resumable('vmd', deepcopy(actor))
    dst.vmd_keys, dst.vmd_ref_actor = None, None
    SHAC._vmd_load_state_dict(dst, state)
    assert torch.equal(dst.vmd_keys, src.vmd_keys) and dst.vmd_h == src.vmd_h
    assert torch.equal(dst.vmd_keybuf.all_keys(), src.vmd_keybuf.all_keys())
    assert dst.vmd_L == 2.0 and dst.vmd_last_kl == 0.07
    for p, q in zip(dst.vmd_ref_actor.parameters(), src.vmd_ref_actor.parameters()):
        assert torch.equal(p, q) and not p.requires_grad


@pytest.mark.parametrize('mode', ['direct', 'vmd'])
def test_resume_without_vmd_state_renews_mid_period(mode):
    _, actor = make_agent(mode)
    a = resumable(mode, actor)
    fill(a.vmd_keybuf)
    a.vmd_keys, a.vmd_ref_actor, a.vmd_ref_encoder, a.epoch = None, None, None, 7  # 7 % 10 != 0
    SHAC._vmd_outer_step(a)
    assert a.vmd_keys is not None and a.vmd_h > 0
    assert (a.vmd_ref_actor is not None) == (mode == 'vmd')


def test_L_adapts_at_renewals_only():
    _, actor = make_agent('vmd')
    a = resumable('vmd', actor)
    fill(a.vmd_keybuf)
    a.vmd_kl_target, a.vmd_L = 0.05, 1.0
    a.epoch = 0
    SHAC._vmd_outer_step(a)  # first renewal: no KL measured yet
    assert a.vmd_L == 1.0
    a.vmd_kl_sum, a.vmd_kl_count, a.epoch = 0.3 * 10, 10, 5  # mid-step: KL 0.3 recorded, L unchanged
    SHAC._vmd_outer_step(a)
    assert a.vmd_L == 1.0 and a.vmd_last_kl == pytest.approx(0.3)
    a.vmd_kl_sum, a.vmd_kl_count, a.epoch = 0.3 * 10, 10, 10  # renewal: last KL 0.3 > 1.5 * 0.05
    SHAC._vmd_outer_step(a)
    assert a.vmd_L == 2.0


def floor_agent(mode='direct', period=10):
    _, actor = make_agent(mode)
    a = resumable(mode, actor, period=period)
    fill(a.vmd_keybuf)
    a.vmd_floor = OmegaConf.create(dict(target=0.05, eta_bar_init=1.0, eta_bar_max=20.0, every=40, warmup=200,
                                        scale_episodes=30, beta=0.5))
    a.vmd_log_eta_bar, a.vmd_floor_beta = 0.0, 0.5
    a.vmd_s, a.vmd_s_frozen, a.vmd_early_rate, a.vmd_floor_ptr = None, False, None, 0
    a.episode_lengths_hist, a.episode_rewards_hist = [], []
    return a


def test_floor_is_zero_until_the_reward_scale_is_estimated_and_gates_early_terminations():
    a = floor_agent()
    a.epoch = 1
    a.episode_lengths = torch.tensor([3, 9, 9, 4])  # steps taken before this one
    done = torch.tensor([True, True, False, False])
    assert torch.equal(SHAC._vmd_after_step(a, done), torch.zeros(4))  # no estimate of s yet
    a.episode_lengths_hist = [10, 4, 10, 6] * 5
    a.episode_rewards_hist = [5.0, 1.0, 6.0, 2.0] * 5
    SHAC._vmd_outer_step(a)
    assert a.vmd_s == pytest.approx(vmd.reward_scale(a.episode_rewards_hist, a.episode_lengths_hist))
    assert not a.vmd_s_frozen  # 20 < scale_episodes
    a.vmd_keybuf.valid[:] = True
    floor = SHAC._vmd_after_step(a, done)
    # env 0 terminates early (step 4 of 10): no bonus; env 1 times out (step 10): bonus; envs 2, 3 continue
    assert floor[0] == 0 and torch.allclose(floor[1:], torch.full((3,), a.vmd_s))
    assert not a.vmd_keybuf.valid[4:, 0].any() and a.vmd_keybuf.valid[:, 2].all()


def test_floor_multiplier_waits_for_warmup_then_rises_with_early_terminations():
    a = floor_agent(mode='vmd', period=10)
    a.episode_lengths_hist = [10] * 30 + [4] * 30  # half of the recent episodes end early
    a.episode_rewards_hist = [5.0] * 30 + [1.0] * 30
    a.epoch = 160  # an update step before the warmup: the rate is measured, eta_bar stays
    SHAC._vmd_outer_step(a)
    assert a.vmd_log_eta_bar == 0.0 and a.vmd_early_rate == pytest.approx(0.5) and a.vmd_s_frozen
    a.episode_lengths_hist += [4] * 20
    a.epoch = 200
    SHAC._vmd_outer_step(a)
    assert a.vmd_log_eta_bar == pytest.approx(0.5)  # saturated deficit: + beta
    a.episode_lengths_hist += [10] * 20
    a.epoch = 240
    SHAC._vmd_outer_step(a)
    assert a.vmd_log_eta_bar == pytest.approx(0.0)  # no early terminations: - beta


def test_mirror_term_is_off_during_its_warmup():
    obs = {'obs': torch.randn(64, 40)}
    mirror, actor = make_agent('vmd', n=64)
    with torch.no_grad():
        for p in actor.mu.parameters():
            p.add_(0.5)  # pi != pi_k, so an active mirror term would change the bonus
    direct, _ = make_agent('direct', n=64)
    mirror.vmd_mirror_warmup, mirror.epoch = 200, 199
    torch.manual_seed(4)
    b_vmd = rollout_bonus(mirror, actor, obs)
    torch.manual_seed(4)
    b_direct = rollout_bonus(direct, actor, obs)
    assert torch.allclose(b_vmd, b_direct) and mirror.vmd_kl_count == 0
    mirror.epoch = 200
    torch.manual_seed(4)
    assert rollout_bonus(mirror, actor, obs).mean() < b_direct.mean() and mirror.vmd_kl_count == 64


def test_critic_targets_use_the_mirror_term_in_place_of_the_entropy():
    T, B = 5, 3
    a = types.SimpleNamespace(
        use_distr_ent=True, offset_by_target_entropy=True, scale_by_target_entropy=True, target_entropy=-4.0,
        with_autoent=False, entropy_coef=0.7, critic_method='one-step', gamma=0.9,
        rew_buf=torch.randn(T, B), next_values=torch.randn(T, B), distr_ent=torch.randn(T, B), logprobs=torch.randn(T, B),
        vmd_mirror_buf=torch.randn(T, B), vmd_mirror_replaces_entropy=True,
    )
    SHAC.compute_target_values_with_entropy(a)
    assert torch.allclose(a.target_values, a.rew_buf + a.vmd_mirror_buf + 0.9 * a.next_values)
    a.vmd_mirror_replaces_entropy = False  # SAPO: alpha * (offset and scaled entropy)
    SHAC.compute_target_values_with_entropy(a)
    ent = (a.distr_ent + 4.0) * 0.5 / 4.0
    assert torch.allclose(a.target_values, a.rew_buf + 0.7 * ent + 0.9 * a.next_values)
