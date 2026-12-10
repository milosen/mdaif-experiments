"""Checks of deep_vmd/mineral/agents/diffrl/vmd.py. CPU only, no simulator needed.

    cd deep_vmd && python -m pytest tests/test_vmd.py -q
"""

import importlib.util
import math
import pathlib

import torch

# load vmd.py directly, so the test needs torch only (not the rest of mineral)
_path = pathlib.Path(__file__).resolve().parents[1] / 'mineral' / 'agents' / 'diffrl' / 'vmd.py'
_spec = importlib.util.spec_from_file_location('vmd', _path)
vmd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vmd)


def test_mixture_normalizes():
    target = vmd.GaussianMixture.ring(4, radius=2.0, std=0.5)
    h = 0.02
    xs = torch.arange(-5, 5, h) + h / 2
    grid = torch.stack(torch.meshgrid(xs, xs, indexing='ij'), dim=-1).reshape(-1, 2)
    mass = target.log_prob(grid).exp().sum() * h * h
    assert abs(mass.item() - 1.0) < 1e-3


def test_kde_matches_smoothed_gaussian():
    # a KDE of N(0, I) samples with bandwidth h estimates N(0, (1 + h^2) I) exactly in expectation
    g = torch.Generator().manual_seed(0)
    keys = torch.randn(50000, 2, generator=g)
    h = 0.2
    queries = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.5, -1.0], [1.5, 1.0]])
    est = vmd.kde_log_density(queries, keys, bandwidth=h)
    var = 1 + h**2
    true = -0.5 * (queries**2).sum(-1) / var - math.log(2 * math.pi * var)
    assert torch.all((est - true).abs() < 0.05), (est, true)


def test_kde_gradient_points_to_the_mode():
    g = torch.Generator().manual_seed(1)
    keys = torch.randn(50000, 2, generator=g)
    q = torch.tensor([[1.5, 0.5], [-0.7, 1.2]], requires_grad=True)
    h = 0.5  # wide enough that the mean-shift noise in the tail is below the tolerance
    vmd.kde_log_density(q, keys, bandwidth=h).sum().backward()
    true = -q.detach() / (1 + h**2)
    assert torch.allclose(q.grad, true, atol=0.1), (q.grad, true)


def test_scott_bandwidth():
    keys = torch.randn(10000, 2)
    assert abs(vmd.scott_bandwidth(keys) - 10000 ** (-1 / 6)) < 0.02


def test_keys_are_constants():
    keys = torch.randn(1000, 2, requires_grad=True)
    q = torch.randn(5, 2, requires_grad=True)
    vmd.kde_log_density(q, keys).sum().backward()
    assert keys.grad is None and q.grad is not None


def test_histogram_kl():
    target = vmd.GaussianMixture.ring(4, radius=2.0, std=0.5)
    g = torch.Generator().manual_seed(2)
    same = target.sample(200000, generator=g)
    kl_same, out = vmd.histogram_kl(same, target, -4.0, 4.0, 64)
    assert kl_same < 0.02 and out < 0.01
    # a single Gaussian at one mode: KL(N(m, s) || mixture) = log 4 up to the overlap of the modes
    one = vmd.GaussianMixture(target.means[:1], 0.5).sample(200000, generator=g)
    kl_one, _ = vmd.histogram_kl(one, target, -4.0, 4.0, 64)
    assert abs(kl_one - math.log(4)) < 0.05, kl_one


def test_key_buffer_window():
    buf = vmd.KeyBuffer(window=2, max_keys=10)
    for i in range(3):
        buf.add(torch.full((4, 3, 2), float(i)))
    keys = buf.snapshot()
    assert keys.shape == (10, 2) and keys.min() >= 1.0


def test_log_ratio_of_squashed_normals_is_the_kl_of_the_base_normals():
    # KL is invariant under the shared bijection tanh, so E_pi[log pi - log pi_k] = KL of the base normals
    _dpath = pathlib.Path(__file__).resolve().parents[1] / 'mineral' / 'nets' / 'distributions.py'
    _dspec = importlib.util.spec_from_file_location('distributions', _dpath)
    dists = importlib.util.module_from_spec(_dspec)
    _dspec.loader.exec_module(dists)
    torch.manual_seed(3)
    mu, sigma = torch.tensor([0.3, -1.0, 2.5]), torch.tensor([0.5, 1.2, 0.8])  # 2.5 saturates tanh
    mu_k, sigma_k = torch.tensor([0.0, -0.5, 2.0]), torch.tensor([0.7, 1.0, 1.0])
    kl_true = torch.distributions.kl_divergence(
        torch.distributions.Normal(mu, sigma), torch.distributions.Normal(mu_k, sigma_k)
    ).sum()
    est = []
    for _ in range(20000):
        d, d_k = dists.SquashedNormal(mu, sigma), dists.SquashedNormal(mu_k, sigma_k)
        a = d.rsample()
        est.append(vmd.log_ratio(d, d_k, a))
    est = torch.stack(est)
    assert torch.isfinite(est).all()
    assert abs(est.mean().item() - kl_true.item()) < 0.03, (est.mean(), kl_true)


def test_histogram_entropy_of_a_uniform_square():
    torch.manual_seed(0)
    x = torch.rand(200000, 2) * 2.0 - 1.0  # uniform on [-1, 1]^2, entropy log 4
    h, coverage, outside = vmd.histogram_entropy(x, -2.0, 2.0, 40)
    assert abs(h - math.log(4.0)) < 0.01
    assert coverage == 400 and outside == 0.0


def test_arena_bump_is_sparse_far_from_the_goal():
    spec = importlib.util.spec_from_file_location('dflex_arena', pathlib.Path(__file__).parents[1] / 'mineral/envs/dflex_arena.py')
    arena = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(arena)  # imports dflex only inside make_arena_ant_cls
    goal = torch.tensor([4.0, 0.0])
    x = torch.tensor([[0.0, 0.0], [4.0, 0.0], [3.5, 0.0]], requires_grad=True)
    b = arena.bump(x, goal, 0.5)
    assert b[0] < 1e-13 and b[1] == 1.0 and 0.5 < b[2] < 0.7
    b.sum().backward()
    assert x.grad[0].abs().max() < 1e-12 and x.grad[2, 0] > 0
