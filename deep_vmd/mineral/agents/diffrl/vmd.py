"""Pieces of visitation mirror descent (VMD) that SHAC/SAPO need for a state-entropy objective.

The benchmark objective is the task return plus the entropy of a feature marginal,

    J(nu) = <r, nu> + w * H(mu_phi),

with mu_phi the law of the features phi(s) under the visitation nu (optionally -w * KL(mu_phi || mu_target)
with a target prior, the prior free energy of the thesis, Chapter 5). Its induced reward at nu_k is,
up to a constant,

    r_k(s, a) = r(s, a) + w * (log mu_target - log mu_k)(phi(s)),   log mu_target = 0 without a target.

This module provides the state part: the target density, a kernel density estimate of log mu_k that is
differentiable in the query point (so that SHAC can backpropagate it through the simulator), a buffer
of recent features that serves as the sample of mu_k, and histogram estimates of the entropy and of
KL(mu_phi || mu_target) for monitoring. The policy part (the mirror term) lives in shac.py.
"""

import math

import torch


class GaussianMixture:
    """Isotropic Gaussian mixture in R^d with equal weights. log_prob is differentiable in x."""

    def __init__(self, means, std, device='cpu'):
        self.means = torch.as_tensor(means, dtype=torch.float32, device=device)  # (M, d)
        self.std = float(std)
        self.num_modes, self.dim = self.means.shape

    @classmethod
    def ring(cls, num_modes, radius, std, dim=2, device='cpu'):
        """num_modes modes evenly spaced on a circle of the given radius around the origin."""
        angles = torch.arange(num_modes, dtype=torch.float32) * (2 * math.pi / num_modes)
        means = torch.stack([radius * torch.cos(angles), radius * torch.sin(angles)], dim=-1)
        assert dim == 2
        return cls(means, std, device=device)

    def log_prob(self, x):
        # x: (..., d)
        diff = x.unsqueeze(-2) - self.means  # (..., M, d)
        sq = (diff**2).sum(-1) / self.std**2
        log_norm = -0.5 * self.dim * math.log(2 * math.pi * self.std**2)
        return torch.logsumexp(-0.5 * sq + log_norm, dim=-1) - math.log(self.num_modes)

    def sample(self, n, generator=None):
        idx = torch.randint(self.num_modes, (n,), generator=generator, device=self.means.device)
        noise = torch.randn(n, self.dim, generator=generator, device=self.means.device)
        return self.means[idx] + self.std * noise


def kde_log_density(queries, keys, bandwidth=None):
    """Gaussian kernel density estimate of log mu(x) from samples `keys` of mu,

        log mu(x) ~ logsumexp_i( -|x - key_i|^2 / (2 h^2) ) - log N - (d/2) log(2 pi h^2).

    The keys are treated as constants and the estimate is differentiable in the queries. Its gradient
    is the mean-shift vector, a smooth direction, unlike that of a nearest-neighbour estimate, which
    points at a single key. The bandwidth defaults to Scott's rule, h = sigma * N^(-1/(d+4)), with
    sigma the mean standard deviation of the keys. queries: (Q, d), keys: (N, d). Returns (Q,).
    """
    keys = keys.detach()
    n, d = keys.shape
    if bandwidth is None:
        bandwidth = scott_bandwidth(keys)
    sq = torch.cdist(queries, keys).pow(2)  # (Q, N)
    log_norm = -math.log(n) - 0.5 * d * math.log(2 * math.pi * bandwidth**2)
    return torch.logsumexp(-0.5 * sq / bandwidth**2, dim=-1) + log_norm


def scott_bandwidth(keys):
    n, d = keys.shape
    return keys.std(0).mean().item() * n ** (-1.0 / (d + 4))


class KeyBuffer:
    """Features of the last `window` iterations, the sample of the current state-feature marginal.

    VMD freezes a snapshot of it at each renewal of the reference; the direct gradient refreshes the
    snapshot every iteration. Rollouts of a window are uniform over the steps of the episodes they
    cut, so the sample is of the undiscounted (clock-chain) visitation, see the README.
    """

    def __init__(self, window, max_keys, generator=None):
        self.window = int(window)
        self.max_keys = int(max_keys)
        self.chunks = []
        self.generator = generator

    def add(self, feats):
        self.chunks.append(feats.detach().reshape(-1, feats.shape[-1]).clone())
        if len(self.chunks) > self.window:
            self.chunks.pop(0)

    def __len__(self):
        return sum(c.shape[0] for c in self.chunks)

    def snapshot(self):
        keys = torch.cat(self.chunks, dim=0)
        if keys.shape[0] > self.max_keys:
            idx = torch.randperm(keys.shape[0], generator=self.generator, device='cpu')[: self.max_keys]
            keys = keys[idx.to(keys.device)]
        return keys


@torch.no_grad()
def histogram(samples, low, high, bins):
    """Histogram of 2-d samples on the square grid [low, high]^2, flattened row-major (cell i * bins + j
    is x in bin i, y in bin j). Returns (p, outside), p normalized over the samples on the grid."""
    assert samples.shape[-1] == 2
    width = (high - low) / bins
    idx = torch.floor((samples - low) / width).long()
    inside = ((idx >= 0) & (idx < bins)).all(-1)
    idx = idx[inside]
    counts = torch.zeros(bins * bins, device=samples.device)
    counts.index_add_(0, idx[:, 0] * bins + idx[:, 1], torch.ones(idx.shape[0], device=samples.device))
    p = counts / counts.sum().clamp_min(1.0)
    return p, 1.0 - inside.float().mean().item()


@torch.no_grad()
def histogram_entropy(samples, low, high, bins):
    """Plug-in differential entropy of 2-d samples, -sum p log p + log(cell area), and coverage, the
    number of visited cells. Returns (entropy, coverage, outside)."""
    p, outside = histogram(samples, low, high, bins)
    mask = p > 0
    cell_area = ((high - low) / bins) ** 2
    entropy = -(p[mask] * p[mask].log()).sum().item() + math.log(cell_area)
    return entropy, int(mask.sum().item()), outside


@torch.no_grad()
def histogram_kl(samples, target, low, high, bins):
    """KL(mu_hat || mu_target) on a square grid [low, high]^2, mu_hat the histogram of `samples`.

    The target is discretized by its density at the cell centres, renormalized on the grid. Returns
    (kl, outside), with `outside` the share of samples off the grid, which the estimate ignores.
    """
    p, outside = histogram(samples, low, high, bins)
    width = (high - low) / bins
    centres = low + width * (torch.arange(bins, device=samples.device, dtype=torch.float32) + 0.5)
    grid = torch.stack(torch.meshgrid(centres, centres, indexing='ij'), dim=-1).reshape(-1, 2)
    log_q = target.log_prob(grid)
    log_q = log_q - torch.logsumexp(log_q, dim=0)

    mask = p > 0
    kl = (p[mask] * (torch.log(p[mask]) - log_q[mask])).sum()
    return kl.item(), outside


def log_ratio(distr, ref_distr, actions):
    """log pi(a|s) - log pi_k(a|s) for actions sampled from distr, summed over action dimensions.

    For squashed normals the tanh Jacobian is the same in both terms and cancels, so the ratio is that
    of the base normals at the pre-tanh sample. The sample is taken from the transform's cache
    (cache_size=1 in mineral's TanhTransform), which is exact even where tanh saturates; inverting a
    saturated action under the reference would overflow. The result is differentiable in the actor's
    parameters, pathwise through the sample, as SAPO's log-probabilities are. Any later sample from
    distr (distr.entropy() draws one) overwrites the cache, so call this first; a stale cache raises.
    """
    if hasattr(distr, 'base_dist') and hasattr(distr, 'transforms'):
        cached = getattr(distr.transforms[0], '_cached_x_y', (None, None))
        if cached[1] is not actions:
            raise RuntimeError('log_ratio: tanh cache does not hold these actions; call it before sampling again')
        u = distr.transforms[0].inv(actions)
        return (distr.base_dist.log_prob(u) - ref_distr.base_dist.log_prob(u)).sum(-1)
    return (distr.log_prob(actions) - ref_distr.log_prob(actions)).sum(-1)
