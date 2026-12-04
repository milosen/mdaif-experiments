"""kNN state-entropy rewards (Liu & Abbeel, 2021) and the PROBE entropy metric (Ashlag et al., 2026)."""

import math

import torch
from torch import nn

import networks

EULER_GAMMA = 0.5772156649015329


@torch.no_grad()
def knn_distances(query, ref, k, same=None, chunk=4096, candidates=4):
    """Distances from each query row to its k nearest neighbors among the rows of `ref`, ascending.

    `same`: (M,) index into `query` of each `ref` row, when `ref` is a subset of `query`; a point is then not
    its own neighbor. torch.cdist's fast mode computes |x|^2 + |y|^2 - 2 x.y, whose float32 error (~1e-3 |x|) swamps
    the nearest-neighbor distances of points on a low-dimensional manifold, and its exact mode is ~25x slower on
    the GPU: the fast mode only picks `candidates` * k candidates (after centering), whose distances are then
    recomputed exactly.
    """
    # (N, F), (M, F) -> (N, k)
    center = ref.mean(0, keepdim=True)
    query, ref = query - center, ref - center
    n_cand = min(candidates * k, ref.shape[0])
    out = []
    for i in range(0, query.shape[0], chunk):
        q = query[i : i + chunk]
        d = torch.cdist(q, ref)
        if same is not None:
            d = d.masked_fill(same[None, :] == torch.arange(i, i + d.shape[0], device=d.device)[:, None], math.inf)
        idx = torch.topk(d, n_cand, dim=-1, largest=False).indices  # (chunk, n_cand)
        exact = (q[:, None, :] - ref[idx]).norm(dim=-1)
        if same is not None:
            exact = exact.masked_fill(same[idx] == torch.arange(i, i + q.shape[0], device=d.device)[:, None], math.inf)
        out.append(torch.topk(exact, k, dim=-1, largest=False).values)
    return torch.cat(out)


def knn_distance(query, ref, k, same=None, chunk=4096):
    """Distance from each query row to its k-th nearest neighbor among the rows of `ref` (knn_distances)."""
    # (N, F), (M, F) -> (N,)
    return knn_distances(query, ref, k, same, chunk)[:, -1]


@torch.no_grad()
def knn_reward(query, ref=None, k=5, c=1.0, max_ref=4096, standardize=True):
    """r = log(c + ||z - z_kNN||), Eq. 6 of Ashlag et al. (2026).

    Neighbors come from `ref`, or, if it is None, from the query set itself (at most `max_ref` random rows of
    it). Computed in float32; with `standardize`, each dimension is scaled by the reference set's mean and
    std, so that c keeps its meaning as the latent's scale drifts.
    """
    # (N, F), (M, F) -> (N,)
    query = query.float()
    same = None
    if ref is None:
        n = query.shape[0]
        # all of the query when it fits: x[randperm(n)[:m]] with m >= n crashes Inductor's randperm-index
        # pattern (torch 2.8), as the no-op slice is dropped
        if n > max_ref:
            idx = torch.randperm(n, device=query.device)[:max_ref]
        else:
            idx = torch.arange(n, device=query.device)
        ref, same = query[idx], idx
    else:
        ref = ref.float()
        if ref.shape[0] > max_ref:
            ref = ref[torch.randperm(ref.shape[0], device=ref.device)[:max_ref]]
    if standardize:
        mean, std = ref.mean(0), ref.std(0) + 1e-6
        query, ref = (query - mean) / std, (ref - mean) / std
    return torch.log(c + knn_distance(query, ref, k, same))


@torch.no_grad()
def knn_log_density(query, ref, k=5):
    """Kozachenko-Leonenko estimate of log p(z) at each query row, from the M rows of `ref` (a sample of p).

    log p(z) = psi(k) - log M - log V_D - D log rho_k(z), with rho_k the distance to the k-th neighbor among
    `ref` and V_D the volume of the unit D-ball. The query rows are not in `ref`. Unlike knn_reward's
    log(c + rho), its level is meaningful: the density is with respect to Lebesgue measure on the query's
    coordinates, so no standardization.
    """
    # (N, D), (M, D) -> (N,)
    query, ref = query.float(), ref.float()
    m, dim = ref.shape
    log_ball = 0.5 * dim * math.log(math.pi) - math.lgamma(0.5 * dim + 1)
    psi_k = -EULER_GAMMA + sum(1.0 / i for i in range(1, k))  # digamma at an integer
    rho = knn_distance(query, ref, k).clamp_min(1e-12)
    return psi_k - math.log(m) - log_ball - dim * torch.log(rho)


@torch.no_grad()
def knn_key_log_rho(keys, k=5, dim=None):
    """Mean over the keys of the log distance to the k-th nearest other key, and the entropy estimate it gives.

    The leave-one-out Kozachenko-Leonenko entropy of the keys' distribution is
    H = -psi(k) + log(M - 1) + log V_d + d mean_j log rho_k^(-j)(x_j), with d the coordinates' dimension D, or
    `dim`: the dimension of the manifold the keys lie on (knn_intrinsic_dim), H then being the entropy with respect
    to its d-dimensional volume.
    """
    # (M, D) -> (), ()
    keys = keys.float()
    m = keys.shape[0]
    dim = keys.shape[1] if dim is None else float(dim)
    log_rho = torch.log(knn_distance(keys, keys, k, same=torch.arange(m, device=keys.device)).clamp_min(1e-12)).mean()
    psi_k = -EULER_GAMMA + sum(1.0 / i for i in range(1, k))
    log_ball = 0.5 * dim * math.log(math.pi) - math.lgamma(0.5 * dim + 1)
    return log_rho, -psi_k + math.log(m - 1) + log_ball + dim * log_rho


@torch.no_grad()
def knn_intrinsic_dim(keys, k=5, chunk=4096):
    """Maximum-likelihood estimate of the dimension d of the manifold the rows of `keys` lie on (Levina & Bickel,
    2004, pooled over the points as in MacKay & Ghahramani's correction).

    Locally the points are a Poisson process of constant density on a d-dimensional ball, so given the distance
    T_k to a point's k-th neighbor, the (T_j / T_k)^d, j < k, are k - 1 sorted uniforms and
    S = sum_j log(T_k / T_j) ~ Gamma(k - 1, rate d). Treating the M points as independent, the pooled sum is
    Gamma(M (k - 1), d), with unbiased estimate d = (M (k - 1) - 1) / sum S. k is the Kozachenko-Leonenko k, so the
    dimension is measured at the scale of the neighbors the entropy uses. k = 2 is TwoNN (Facco et al., 2017).
    """
    # (M, D) -> ()
    keys = keys.float()
    m = keys.shape[0]
    t = knn_distances(keys, keys, k, same=torch.arange(m, device=keys.device), chunk=chunk).clamp_min(1e-12)
    total = torch.log(t[:, -1:] / t[:, :-1]).sum()
    return (m * (k - 1) - 1) / total


@torch.no_grad()
def knn_occupancy_reward(query, keys, key_log_rho, k=5, dim=None):
    """-log nu(s) - H(nu), from keys sampled from nu (results/compare/dreamer/resetting_chain_reward.tex).

    With the Kozachenko-Leonenko estimate of both terms the constants cancel:
    D (log rho_k(s) - mean_j log rho_k^(-j)(x_j)) + log(M / (M - 1)), with `key_log_rho` the mean (knn_key_log_rho).
    Its mean over fresh samples of nu is about 0, and it does not depend on the scale of the coordinates. `dim`: the
    manifold's dimension d in place of D, as in knn_key_log_rho.
    """
    # (N, D), (M, D) -> (N,)
    m = keys.shape[0]
    dim = keys.shape[1] if dim is None else dim  # a number or a 0-dim tensor
    rho = knn_distance(query.float(), keys.float(), k).clamp_min(1e-12)
    return dim * (torch.log(rho) - key_log_rho) + math.log(m / (m - 1))


def survival_td_loss(z, z_next, term_next, first_next, disc, z_max):
    """Mean squared TD error of Z(s_t) against disc (1 - term_{t+1}) (1 + Z_slow(s_{t+1})), in units of z_max.

    z: (B, T-1, 1) the critic at s_t; z_next: (B, T-1, 1) the slow critic at s_{t+1}; term_next, first_next: the
    flags of s_{t+1}. A transition into the first state of the next episode is masked.
    """
    target = disc * (1 - term_next) * (1 + z_next.detach())
    mask = 1 - first_next
    return (mask * ((z - target) / z_max).pow(2)).sum() / mask.sum().clamp_min(1)


class SurvivalCritic(nn.Module):
    """Z(s): the discounted number of decisions after s, sum_{t>=1} disc^t P(alive at t), in [0, z_max].

    Trained by TD on replay with the real termination flags, Z(s_t) <- disc (1 - term_{t+1}) (1 + Z(s_{t+1})), as
    the survival critic Q_Z of sdh/as_sac.py. 1 + Z(s_0) at the start states is the expected discounted episode
    length L of the resetting chain. A scaled sigmoid keeps it in range, z_max = disc / (1 - disc).
    """

    def __init__(self, config, feat_size, z_max):
        super().__init__()
        self.z_max = float(z_max)
        self.mlp = networks.MLP(config, feat_size)
        self.out = nn.Linear(self.mlp.out_dim, 1)

    def forward(self, feat):
        # (..., F) -> (..., 1)
        return self.z_max * torch.sigmoid(self.out(self.mlp(feat.detach())).float())


@torch.no_grad()
def episode_entropy(x, k=5):
    """PROBE's entropy metric: mean over an episode of log(1 + k-th neighbor distance) within the episode.

    As in LatEnt's utils.compute_state_entropy, the k-th value counts the point itself (distance 0), so it is
    the (k-1)-th neighbor; kept so the numbers are comparable to the paper's.
    """
    # (T, F) -> ()
    d = torch.cdist(x.float(), x.float())
    return torch.log(1 + torch.kthvalue(d, k, dim=-1).values).mean()


class KNNSpace(nn.Module):
    """The space the kNN reward is computed in.

    feat / deter / stoch: the RSSM features themselves.
    proj_random: a fixed random linear map of feat to `dim` dimensions (distances are roughly preserved).
    proj_learned: a linear map of feat to `dim` dimensions, trained (on detached feat) together with a
        predictor of the next observation from (projection, action); see `loss`.
    """

    def __init__(self, config, feat_size, deter_size, act_dim, obs_dim):
        super().__init__()
        self.space = str(config.space)
        self.deter_size = deter_size
        dim = int(config.proj_dim)
        if self.space == "proj_random":
            self.register_buffer("w", torch.randn(feat_size, dim) / math.sqrt(dim))
        elif self.space == "proj_learned":
            self.proj = nn.Linear(feat_size, dim)
            self.pred = networks.MLP(config.pred, dim + act_dim)
            self.pred_out = nn.Linear(self.pred.out_dim, obs_dim)
        elif self.space not in ("feat", "deter", "stoch"):
            raise NotImplementedError(self.space)
        if str(config.source) == "head":
            self.head = networks.MLP(config.head, feat_size)
            self.head_out = nn.Linear(self.head.out_dim, 1)

    def forward(self, feat):
        # (..., F) -> (..., F')
        feat = feat.detach()
        if self.space == "feat":
            return feat
        if self.space == "stoch":  # get_feat is cat([stoch, deter])
            return feat[..., : -self.deter_size]
        if self.space == "deter":
            return feat[..., -self.deter_size :]
        if self.space == "proj_random":
            return feat.float() @ self.w
        return self.proj(feat)

    def predict(self, feat):
        """The head's estimate of the kNN reward of each state; (..., F) -> (..., 1)."""
        return self.head_out(self.head(feat.detach())).float()

    def loss(self, feat, action, next_obs):
        """Next-observation prediction from (projection of the detached feat, action); None unless proj_learned."""
        # (B, T, F), (B, T, A), (B, T, O) -> ()
        if self.space != "proj_learned":
            return None
        x = torch.cat([self(feat), action], -1)
        return (self.pred_out(self.pred(x)).float() - next_obs.float()).pow(2).sum(-1).mean()
