import copy
import math
from collections import OrderedDict

import torch
import torch.nn.functional as F
from tensordict import TensorDict
from torch import nn
from torch.amp import autocast
from torch.optim.lr_scheduler import LambdaLR

import intrinsic
import networks
import rssm
import tools
from networks import Projector
from optim import LaProp, clip_grad_agc_
from tools import to_f32

COMPUTE_DTYPE = torch.bfloat16
MAX_CONSECUTIVE_NONFINITE = 1000
MPO_FLOAT_EPSILON = 1e-8
MPO_MIN_LOG_DUAL = -18.0


class Dreamer(nn.Module):
    def __init__(self, config, obs_space, act_space):
        super().__init__()
        self.device = torch.device(config.device)
        self.act_entropy = float(config.act_entropy)
        self.kl_free = float(config.kl_free)
        self.imag_horizon = int(config.imag_horizon)
        self.horizon = int(config.horizon)
        self.lamb = float(config.lamb)
        self.return_ema = networks.ReturnEMA(device=self.device)
        self.act_dim = act_space.n if hasattr(act_space, "n") else sum(act_space.shape)
        self.rep_loss = str(config.rep_loss)

        # World model components
        shapes = {k: tuple(v.shape) for k, v in obs_space.spaces.items()}
        self.encoder = networks.MultiEncoder(config.encoder, shapes)
        self.embed_size = self.encoder.out_dim
        self.rssm = rssm.RSSM(
            config.rssm,
            self.embed_size,
            self.act_dim,
        )
        self.reward = networks.MLPHead(config.reward, self.rssm.feat_size)
        self.cont = networks.MLPHead(config.cont, self.rssm.feat_size)

        config.actor.shape = (act_space.n,) if hasattr(act_space, "n") else tuple(map(int, act_space.shape))
        self.act_discrete = False
        if hasattr(act_space, "multi_discrete"):
            config.actor.dist = config.actor.dist.multi_disc
            self.act_discrete = True
        elif hasattr(act_space, "discrete"):
            config.actor.dist = config.actor.dist.disc
            self.act_discrete = True
        else:
            config.actor.dist = config.actor.dist.cont

        # Actor-critic components
        self.actor = networks.MLPHead(config.actor, self.rssm.feat_size)
        self.value = networks.MLPHead(config.critic, self.rssm.feat_size)
        self.slow_target_update = int(config.slow_target_update)
        self.slow_target_fraction = float(config.slow_target_fraction)
        self._slow_value = copy.deepcopy(self.value)
        for param in self._slow_value.parameters():
            param.requires_grad = False
        self._slow_value_updates = 0

        # Actor updates other than REINFORCE keep a lagged target policy pi_k, hard-copied every `target_update`
        # updates; the imagined rollouts come from it. mpo: mpo.py's E- and M-step and duals. ppo: the clipped
        # likelihood ratio to pi_k. mdpo: the ratio with a KL(pi || pi_k) penalty, on-policy MDPO's mirror step.
        actor_update = str(config.actor_update)
        assert actor_update in ("reinforce", "mpo", "ppo", "mdpo"), actor_update
        self.mpo = actor_update == "mpo"
        self.ppo = actor_update if actor_update in ("ppo", "mdpo") else None
        self.target_policy = self.mpo or bool(self.ppo)
        if self.target_policy:
            assert not self.act_discrete
            self._target_actor = copy.deepcopy(self.actor)
            for param in self._target_actor.parameters():
                param.requires_grad = False
            self._target_updates = 0
        if self.ppo:
            pc = config.ppo
            self.ppo_clip = float(pc.clip)
            self.ppo_kl = float(pc.kl)
            self.target_update = int(pc.target_update)
        if self.mpo:
            mc = config.mpo
            self.mpo_samples = int(mc.samples)
            self.mpo_states = int(mc.states)
            self.mpo_eps_eta = float(mc.eps_eta)
            self.mpo_eps_mean = float(mc.eps_mean)
            self.mpo_eps_std = float(mc.eps_std)
            self.mpo_act_entropy = float(mc.act_entropy)
            self.target_update = int(mc.target_update)
            act_dim = config.actor.shape[0]
            self.log_eta = nn.Parameter(torch.full((1,), float(mc.init_log_eta)))
            self.log_alpha_mean = nn.Parameter(torch.full((act_dim,), float(mc.init_log_alpha)))
            self.log_alpha_std = nn.Parameter(torch.full((act_dim,), float(mc.init_log_alpha)))
            self._dual_params = [self.log_eta, self.log_alpha_mean, self.log_alpha_std]
            self._dual_optimizer = torch.optim.Adam(self._dual_params, lr=float(mc.dual_lr))

        # Slow model refit: after `warmup` updates (both trained), blocks of `every` updates, whose first `updates`
        # train only the world model and the rest only the actor-critic, on the model the block's refit left
        rc = config.refit
        self.refit_every = int(rc.every)
        self.refit_updates = int(rc.updates)
        self.refit_warmup = int(rc.warmup)
        assert self.refit_updates < self.refit_every or not self.refit_every
        self._refit_count = 0

        self._loss_scales = dict(config.loss_scales)
        self._log_grads = bool(config.log_grads)

        modules = {
            "rssm": self.rssm,
            "actor": self.actor,
            "value": self.value,
            "reward": self.reward,
            "cont": self.cont,
            "encoder": self.encoder,
        }

        if self.rep_loss == "dreamer":
            self.decoder = networks.MultiDecoder(
                config.decoder,
                self.rssm._deter,
                self.rssm.flat_stoch,
                shapes,
            )
            recon = self._loss_scales.pop("recon")
            self._loss_scales.update({k: recon for k in self.decoder.all_keys})
            modules.update({"decoder": self.decoder})
        elif self.rep_loss == "r2dreamer" or self.rep_loss == "infonce":
            # add projector for latent to embedding
            self.prj = Projector(self.rssm.feat_size, self.embed_size)
            modules.update({"projector": self.prj})
            self.barlow_lambd = float(config.r2dreamer.lambd)
        elif self.rep_loss == "dreamerpro":
            dpc = config.dreamer_pro
            self.warm_up = int(dpc.warm_up)
            self.num_prototypes = int(dpc.num_prototypes)
            self.proto_dim = int(dpc.proto_dim)
            self.temperature = float(dpc.temperature)
            self.sinkhorn_eps = float(dpc.sinkhorn_eps)
            self.sinkhorn_iters = int(dpc.sinkhorn_iters)
            self.ema_update_every = int(dpc.ema_update_every)
            self.ema_update_fraction = float(dpc.ema_update_fraction)
            self.freeze_prototypes_iters = int(dpc.freeze_prototypes_iters)
            self.aug_max_delta = float(dpc.aug.max_delta)
            self.aug_same_across_time = bool(dpc.aug.same_across_time)
            self.aug_bilinear = bool(dpc.aug.bilinear)

            self._prototypes = nn.Parameter(torch.randn(self.num_prototypes, self.proto_dim))
            self.obs_proj = nn.Linear(self.embed_size, self.proto_dim)
            self.feat_proj = nn.Linear(self.rssm.feat_size, self.proto_dim)
            self._ema_encoder = copy.deepcopy(self.encoder)
            self._ema_obs_proj = copy.deepcopy(self.obs_proj)
            for param in self._ema_encoder.parameters():
                param.requires_grad = False
            for param in self._ema_obs_proj.parameters():
                param.requires_grad = False
            self._ema_updates = 0
            modules.update({
                "prototypes": self._prototypes,
                "obs_proj": self.obs_proj,
                "feat_proj": self.feat_proj,
                "ema_encoder": self._ema_encoder,
                "ema_obs_proj": self._ema_obs_proj,
            })

        # Intrinsic kNN state-entropy reward
        ic = config.intrinsic
        self.intrinsic = str(ic.type)
        self.knn_k = int(ic.k)
        self.knn_c = float(ic.c)
        self.knn_max_ref = int(ic.max_ref)
        self.knn_standardize = bool(ic.standardize)
        self.knn_reference = str(ic.reference)
        self.knn_replay_value = str(ic.replay_value)
        self.knn_scale = float(ic.scale)
        self.task_scale = float(ic.task_scale)
        self.knn_center = bool(ic.center)
        self.knn_source = str(ic.source)
        assert self.intrinsic in ("none", "knn"), self.intrinsic
        assert self.knn_source in ("imag", "head"), self.knn_source
        assert self.knn_reference in ("imag", "replay", "target"), self.knn_reference
        assert self.knn_replay_value in ("off", "knn"), self.knn_replay_value
        if self.intrinsic == "knn":
            obs_dim = sum(sum(v) for v in self.encoder.mlp_shapes.values())
            self.knn_space = intrinsic.KNNSpace(ic, self.rssm.feat_size, self.rssm._deter, self.act_dim, obs_dim)
            modules.update({"knn_space": self.knn_space})
        # reference target: the neighbors of the kNN reward are a fixed sample of the target policy's occupancy in
        # the model, so that the reward is one function of the state for the whole mirror step
        self.knn_key_rollouts = int(ic.key_rollouts)
        self.knn_key_horizon = int(ic.key_horizon)
        self.knn_key_discount = bool(ic.key_discount)
        self.knn_key_start = str(ic.key_start)
        assert self.knn_key_start in ("prior", "replay"), self.knn_key_start
        # key_start replay: a ring of the posteriors of replayed start states (key_rollouts of them)
        self._start_stoch = self._start_deter = None
        self._start_count = 0
        if self.knn_reference == "target":
            assert self.intrinsic == "knn" and self.target_policy and self.knn_source == "imag"
            assert self.knn_key_rollouts * self.knn_key_horizon >= self.knn_max_ref
            self.register_buffer("_knn_keys", torch.zeros(self.knn_max_ref, self.rssm.feat_size))
            self._knn_key_metrics = {}
        # reward proxy: log(c + rho_k), optionally centered. occupancy: the mirror step on the resetting chain
        # (results/compare/dreamer/resetting_chain_reward.tex, option b): the whole objective E_nu[r] + beta H(nu)
        # lives on the chain whose stationary distribution nu_k is pi_k's normalized discounted occupancy, and its
        # per-step reward in the Bellman machinery is (r - rho_k + beta (-log nu_k(s) - H(nu_k))) / L_k. nu_k is
        # sampled by the keys; rho_k = E_nu_k[r] is the reward head's mean over them; L_k, the expected discounted
        # episode length, comes from a survival critic. All three are frozen for the mirror step.
        self.knn_form = str(ic.reward)
        self.knn_actor_length = bool(ic.get("actor_length", False))
        self.knn_dim = str(ic.get("dim", "ambient"))
        assert self.knn_dim in ("ambient", "intrinsic"), self.knn_dim
        assert self.knn_form in ("proxy", "occupancy"), self.knn_form
        if self.knn_form == "occupancy":
            assert self.knn_reference == "target" and not self.knn_center and not self.knn_standardize
            assert self.knn_key_discount, "the keys must sample nu_k, the discounted occupancy"
            assert not self.mpo, "the MPO critic's one-step Q does not use the chain's reward"
            disc = 1 - 1 / self.horizon
            self.survival = intrinsic.SurvivalCritic(config.survival, self.rssm.feat_size, disc / (1 - disc))
            self._slow_survival = copy.deepcopy(self.survival)
            for param in self._slow_survival.parameters():
                param.requires_grad = False
            modules.update({"survival": self.survival})
            self.register_buffer("_knn_key_log_rho", torch.zeros(()))
            # the keys' manifold dimension (intrinsic.knn_intrinsic_dim) of dim intrinsic; 0: the coordinates' D
            self.register_buffer("_chain_dim", torch.zeros(()))
            self.register_buffer("_chain_rho", torch.zeros(()))
            # until the critic has seen a start state, the longest episode: the smallest step
            self.register_buffer("_chain_l", torch.full((), 1 / (1 - disc)))
            self._survival_l0 = None  # running mean of 1 + Z(s_0) over the replayed start states
        # Linear probe of the true state from the (detached) latent, if the env passes it as log_state
        if "log_state" in shapes:
            self.state_probe = nn.Linear(self.rssm.feat_size, shapes["log_state"][-1])
            modules.update({"state_probe": self.state_probe})
        # count number of parameters in each module
        for key, module in modules.items():
            if isinstance(module, nn.Parameter):
                print(f"{module.numel():>14,}: {key}")
            else:
                print(f"{sum(p.numel() for p in module.parameters()):>14,}: {key}")
        self._named_params = OrderedDict()
        for name, module in modules.items():
            if isinstance(module, nn.Parameter):
                self._named_params[name] = module
            else:
                for param_name, param in module.named_parameters():
                    self._named_params[f"{name}.{param_name}"] = param
        print(f"Optimizer has: {sum(p.numel() for p in self._named_params.values())} parameters.")

        def _agc(params):
            clip_grad_agc_(params, float(config.agc), float(config.pmin), foreach=True)

        self._agc = _agc
        self._optimizer = LaProp(
            self._named_params.values(),
            lr=config.lr,
            betas=(config.beta1, config.beta2),
            eps=config.eps,
        )

        def lr_lambda(step):
            if config.warmup:
                return min(1.0, (step + 1) / config.warmup)
            return 1.0

        self._scheduler = LambdaLR(self._optimizer, lr_lambda=lr_lambda)
        # Non-finite gradient bookkeeping (the skip decision already syncs every step).
        self._nf_tensors = 0  # cumulative non-finite gradient tensors
        self._nf_skipped = 0  # cumulative updates dropped
        self._nf_streak = 0  # consecutive updates dropped, reset on any good step

        self.train()
        self.clone_and_freeze()
        if config.compile:
            print("Compiling update function with torch.compile...")
            self._cal_grad = torch.compile(self._cal_grad, mode="reduce-overhead")

    def _update_slow_target(self):
        """Update slow-moving value target network."""
        if self._slow_value_updates % self.slow_target_update == 0:
            with torch.no_grad():
                mix = self.slow_target_fraction
                for v, s in zip(self.value.parameters(), self._slow_value.parameters()):
                    s.data.copy_(mix * v.data + (1 - mix) * s.data)
                if self.knn_form == "occupancy":
                    for v, s in zip(self.survival.parameters(), self._slow_survival.parameters()):
                        s.data.copy_(mix * v.data + (1 - mix) * s.data)
        self._slow_value_updates += 1

    @torch.no_grad()
    def _update_target_policy(self, new_block=False):
        """Hard copy of the policy into the target policy pi_k, which the trust region is measured against.

        A refit starts a new mirror step: the reward's neighbors have to be in the refit model's latent space.
        """
        if new_block:
            self._target_updates = 0
        if self._target_updates % self.target_update == 0:
            for a, t in zip(self.actor.parameters(), self._target_actor.parameters()):
                t.data.copy_(a.data)
            if self.intrinsic == "knn" and self.knn_reference == "target":
                self._update_knn_keys()
        self._target_updates += 1

    @torch.no_grad()
    def _update_knn_keys(self):
        """Roll the target policy out of the model's initial state, and keep a fixed-size sample of the states.

        The rollouts start from the state after a reset: with `key_start` prior, the one of rssm.obs_step with its
        prior in place of the posterior; with replay, the posteriors of replayed start states (`_store_starts`),
        which fall back to the prior until one has been seen. An imagined
        rollout survives each state with the probability of the continuation head. With `key_discount`, step t
        has the weight disc^t P(alive at t), the expected survival rather than a sampled one, and the keys are drawn
        from all the states without replacement: they sample the discounted occupancy nu_k, and no key is a
        duplicate even while the continuation head ends most rollouts early (a duplicate's distance to its k-th
        neighbor is 0). Z_k = (1 - disc) sum_t disc^t P(alive at t), with the survivors at the horizon assumed to
        live on (Z_k = 1 without termination), is the mass of the discounted occupancy d_k = Z_k nu_k.
        """
        with autocast(device_type=self.device.type, dtype=COMPUTE_DTYPE):
            B = self.knn_key_rollouts
            if self.knn_key_start == "replay" and self._start_count:
                # s_0 ~ mu: posteriors of real start states, encoded like every state the reward is evaluated on
                idx = torch.randint(min(self._start_count, B), (B,), device=self.device)
                stoch, deter = self._start_stoch[idx], self._start_deter[idx]
            else:
                stoch, deter = self._frozen_rssm.initial(B)
                action = torch.zeros(B, self.act_dim, dtype=torch.float32, device=self.device)
                stoch, deter = self._frozen_rssm.img_step(stoch, deter, action)
            alive = torch.ones(B, 1, device=self.device)
            feats, alives = [], []
            for _ in range(self.knn_key_horizon):
                feat = self._frozen_rssm.get_feat(stoch, deter)
                feats.append(feat)
                cont = self._frozen_cont(feat).mean.float().clamp(0, 1)
                if self.knn_key_discount:
                    # a terminal state is not a state of the chain (it restarts instead), so a state's weight
                    # includes its own continuation, as Dreamer's loss weights do
                    alive = alive * cont
                    alives.append(alive)
                else:
                    alives.append(alive)
                    alive = alive * torch.bernoulli(cont)
                action = self._target_actor(feat).rsample()
                stoch, deter = self._frozen_rssm.img_step(stoch, deter, action)
            disc = 1 - 1 / self.horizon
            # (H, 1)
            discount = disc ** torch.arange(self.knn_key_horizon, device=self.device, dtype=torch.float32)[:, None]
            # (H, B)
            alives = torch.stack(alives, 0).reshape(self.knn_key_horizon, B)
            log_z = torch.log((1 - disc) * (discount * alives).sum(0).mean() + disc**self.knn_key_horizon * alive.mean())
            # (N, F), (N,)
            feats = torch.stack(feats, 0).reshape(-1, feats[0].shape[-1])
            alives = alives.reshape(-1)
            if self.knn_key_discount:
                # (N,), float32 and floored so a long product of survival probabilities cannot underflow to 0
                weights = (alives.reshape(self.knn_key_horizon, B) * discount).reshape(-1).clamp_min(1e-30)
                idx = torch.multinomial(weights, self.knn_max_ref, replacement=False)
            else:
                n_alive = int(alives.sum())
                # with replacement only when too few survive, as duplicates shrink the distance to the k-th neighbor
                idx = torch.multinomial(alives, self.knn_max_ref, replacement=n_alive < self.knn_max_ref)
            self._knn_keys.copy_(feats[idx].float())
            self._knn_key_metrics = {
                "knn_keys/alive": alives.mean().item(),
                "knn_keys/length": log_z.exp().item() / (1 - disc),  # L_k from the model's rollouts, for comparison
            }
            if self.knn_form == "occupancy":
                with autocast(device_type=self.device.type, enabled=False):
                    key_z = self.knn_space(self._knn_keys)
                    if self.knn_dim == "intrinsic":
                        self._chain_dim.copy_(intrinsic.knn_intrinsic_dim(key_z, self.knn_k))
                    dim = self._chain_dim.item() if self.knn_dim == "intrinsic" else None
                    log_rho, entropy = intrinsic.knn_key_log_rho(key_z, self.knn_k, dim)
                self._knn_key_log_rho.copy_(log_rho)
                self._chain_rho.copy_(self._frozen_reward(self._knn_keys).mode().float().mean())
                if self._survival_l0 is not None:
                    self._chain_l.fill_(self._survival_l0)
                self._knn_key_metrics.update({"chain/entropy": entropy.item(), "chain/rho": self._chain_rho.item(),
                                              "chain/length": self._chain_l.item(),
                                              "chain/dim": dim or float(key_z.shape[-1])})
            if hasattr(self, "state_probe") and self.state_probe.out_features == 3:
                # (N, S): Masked Pendulum's state (cos, sin, θdot), read by the probe the agent trains on real states
                state = self.state_probe(self._knn_keys.to(self.state_probe.weight.dtype)).float()
                self._knn_key_metrics["knn_keys/cos_mean"] = state[:, 0].mean().item()
                self._knn_key_metrics["knn_keys/upper"] = (state[:, 0] > 0).float().mean().item()
                self._knn_key_metrics["knn_keys/balanced"] = (state[:, 0] > 0.85).float().mean().item()

    @torch.no_grad()
    def _store_starts(self, stoch, deter, is_first):
        """Keep the posteriors of the batch's start states in a ring of key_rollouts entries (copies: the compiled
        update's outputs are overwritten by its next call)."""
        # (B, T, S, K), (B, T, D), (B, T[, 1])
        first = is_first.reshape(stoch.shape[:2]).bool()
        n = int(first.sum())
        if not n:
            return
        cap = self.knn_key_rollouts
        if self._start_stoch is None:
            self._start_stoch = torch.zeros(cap, *stoch.shape[2:], dtype=stoch.dtype, device=stoch.device)
            self._start_deter = torch.zeros(cap, *deter.shape[2:], dtype=deter.dtype, device=deter.device)
        idx = (self._start_count + torch.arange(min(n, cap), device=stoch.device)) % cap
        self._start_stoch[idx] = stoch[first][-cap:]
        self._start_deter[idx] = deter[first][-cap:]
        self._start_count += n

    def _refit_phase(self):
        """Which parameters this update trains: "both", "model" or "policy"; and whether a mirror block starts."""
        count = self._refit_count
        self._refit_count += 1
        if not self.refit_every or count < self.refit_warmup:
            return "both", False
        phase = (count - self.refit_warmup) % self.refit_every
        return ("model", False) if phase < self.refit_updates else ("policy", phase == self.refit_updates)

    def _drop_grads(self, phase):
        """Parameters without a gradient keep their value and their optimizer state."""
        if phase == "both":
            return
        for name, param in self._named_params.items():
            policy = name.startswith(("actor.", "value.", "survival."))
            if (policy and phase == "model") or (not policy and phase == "policy" and not name.startswith("state_probe.")):
                param.grad = None
        if phase == "model" and self.mpo:
            for param in self._dual_params:
                param.grad = None

    def train(self, mode=True):
        super().train(mode)
        # slow_value should be always eval mode
        self._slow_value.train(False)
        if self.target_policy:
            self._target_actor.train(False)
        if self.knn_form == "occupancy":
            self._slow_survival.train(False)
        return self

    def clone_and_freeze(self):
        # NOTE: "requires_grad" affects whether a parameter is updated
        # not whether gradients flow through its operations
        self._frozen_encoder = copy.deepcopy(self.encoder)
        for (name_orig, param_orig), (name_new, param_new) in zip(
            self.encoder.named_parameters(), self._frozen_encoder.named_parameters()
        ):
            assert name_orig == name_new
            param_new.data = param_orig.data
            param_new.requires_grad_(False)

        self._frozen_rssm = copy.deepcopy(self.rssm)
        for (name_orig, param_orig), (name_new, param_new) in zip(
            self.rssm.named_parameters(), self._frozen_rssm.named_parameters()
        ):
            assert name_orig == name_new
            param_new.data = param_orig.data
            param_new.requires_grad_(False)

        self._frozen_reward = copy.deepcopy(self.reward)
        for (name_orig, param_orig), (name_new, param_new) in zip(
            self.reward.named_parameters(), self._frozen_reward.named_parameters()
        ):
            assert name_orig == name_new
            param_new.data = param_orig.data
            param_new.requires_grad_(False)

        self._frozen_cont = copy.deepcopy(self.cont)
        for (name_orig, param_orig), (name_new, param_new) in zip(
            self.cont.named_parameters(), self._frozen_cont.named_parameters()
        ):
            assert name_orig == name_new
            param_new.data = param_orig.data
            param_new.requires_grad_(False)

        self._frozen_actor = copy.deepcopy(self.actor)
        for (name_orig, param_orig), (name_new, param_new) in zip(
            self.actor.named_parameters(), self._frozen_actor.named_parameters()
        ):
            assert name_orig == name_new
            param_new.data = param_orig.data
            param_new.requires_grad_(False)

        self._frozen_value = copy.deepcopy(self.value)
        for (name_orig, param_orig), (name_new, param_new) in zip(
            self.value.named_parameters(), self._frozen_value.named_parameters()
        ):
            assert name_orig == name_new
            param_new.data = param_orig.data
            param_new.requires_grad_(False)

        self._frozen_slow_value = copy.deepcopy(self._slow_value)
        for (name_orig, param_orig), (name_new, param_new) in zip(
            self._slow_value.named_parameters(), self._frozen_slow_value.named_parameters()
        ):
            assert name_orig == name_new
            param_new.data = param_orig.data
            param_new.requires_grad_(False)

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        # Re-establish shared memory after moving the model to a new device
        self.clone_and_freeze()
        return self

    @torch.no_grad()
    def act(self, obs, state, eval=False):
        """Policy inference step, in COMPUTE_DTYPE like the rest of the model."""
        with autocast(device_type=self.device.type, dtype=COMPUTE_DTYPE):
            return self._act(obs, state, eval)

    @torch.no_grad()
    def _act(self, obs, state, eval=False):
        # obs: dict of (B, *), state: (stoch: (B, S, K), deter: (B, D), prev_action: (B, A))
        torch.compiler.cudagraph_mark_step_begin()
        p_obs = self.preprocess(obs)
        # (B, E)
        embed = self._frozen_encoder(p_obs)
        prev_stoch, prev_deter, prev_action = (
            state["stoch"],
            state["deter"],
            state["prev_action"],
        )
        # (B, S, K), (B, D)
        stoch, deter, _ = self._frozen_rssm.obs_step(prev_stoch, prev_deter, prev_action, embed, obs["is_first"])
        # (B, F)
        feat = self._frozen_rssm.get_feat(stoch, deter)
        action_dist = self._frozen_actor(feat)
        # (B, A)
        action = action_dist.mode if eval else action_dist.rsample()
        return action, TensorDict(
            {"stoch": stoch, "deter": deter, "prev_action": action},
            batch_size=state.batch_size,
        )

    @torch.no_grad()
    def get_initial_state(self, B):
        stoch, deter = self.rssm.initial(B)
        action = torch.zeros(B, self.act_dim, dtype=torch.float32, device=self.device)
        return TensorDict({"stoch": stoch, "deter": deter, "prev_action": action}, batch_size=(B,))

    @torch.no_grad()
    def video_pred(self, data, initial):
        torch.compiler.cudagraph_mark_step_begin()
        p_data = self.preprocess(data)
        return self._video_pred(p_data, initial)

    def _video_pred(self, data, initial):
        """Video prediction utility."""
        if self.rep_loss != "dreamer":
            raise NotImplementedError("video_pred requires decoder and is only supported when rep_loss == 'dreamer'.")

        B = min(data["action"].shape[0], 6)
        # (B, T, E)
        embed = self.encoder(data)

        post_stoch, post_deter, _ = self.rssm.observe(
            embed[:B, :5],
            data["action"][:B, :5],
            tuple(val[:B] for val in initial),
            data["is_first"][:B, :5],
        )
        recon = self.decoder(post_stoch, post_deter)["image"].mode()[:B]
        init_stoch, init_deter = post_stoch[:, -1], post_deter[:, -1]
        prior_stoch, prior_deter = self.rssm.imagine_with_action(
            init_stoch,
            init_deter,
            data["action"][:B, 5:],
        )
        openl = self.decoder(prior_stoch, prior_deter)["image"].mode()
        model = torch.cat([recon[:, :5], openl], 1)
        truth = data["image"][:B]
        error = (model - truth + 1.0) / 2.0
        return torch.cat([truth, model, error], 2)

    def update(self, replay_buffer):
        """Sample a batch from replay and perform one optimization step."""
        data, index, initial = replay_buffer.sample()
        torch.compiler.cudagraph_mark_step_begin()
        p_data = self.preprocess(data)
        self._update_slow_target()
        refit_phase, new_block = self._refit_phase()
        if self.target_policy:
            self._update_target_policy(new_block)
        if self.rep_loss == "dreamerpro":
            self.ema_update()
        metrics = {}
        with autocast(device_type=self.device.type, dtype=COMPUTE_DTYPE):
            (stoch, deter), mets = self._cal_grad(p_data, initial)
        self._drop_grads(refit_phase)
        if self.knn_key_start == "replay":
            self._store_starts(stoch, deter, p_data["is_first"])
        if self.refit_every:
            mets["refit/model_trains"] = float(refit_phase != "policy")
        if self.knn_reference == "target":
            mets.update(self._knn_key_metrics)
        if self.knn_form == "occupancy":
            # running mean of 1 + Z(s_0) over the replayed start states; the next mirror step freezes it as L_k
            count = float(mets.pop("survival/start_count"))
            start_sum = float(mets.pop("survival/start_sum"))
            if count:
                length = start_sum / count
                self._survival_l0 = length if self._survival_l0 is None else 0.99 * self._survival_l0 + 0.01 * length
            if self._survival_l0 is not None:
                mets["survival/length"] = self._survival_l0
        if self.rep_loss == "dreamerpro" and self._ema_updates < self.freeze_prototypes_iters:
            self._prototypes.grad.zero_()
        if self._log_grads:
            old_params = [p.data.clone().detach() for p in self._named_params.values()]
            grads = [p.grad for p in self._named_params.values() if p.grad is not None]  # log grads before clipping
            grad_norm = tools.compute_global_norm(grads)
            grad_rms = tools.compute_rms(grads)
            mets["opt/grad_norm"] = grad_norm
            mets["opt/grad_rms"] = grad_rms
        # Drop the update if any gradient is non-finite. bfloat16 rules out overflow but not nan from invalid
        # ops (0/0, log 0), and nan is absorbing. Must precede AGC, whose 1/max(gnorm/upper, 1) maps inf to
        # 0*inf = nan. A non-finite element makes its tensor's norm non-finite.
        _grads = [q.grad for q in self._named_params.values() if q.grad is not None]
        n_bad = 0
        if _grads:
            n_bad = int((~torch.isfinite(torch.stack(torch._foreach_norm(_grads)))).sum())
        self._nf_tensors += n_bad
        if n_bad:
            self._nf_streak += 1
            self._nf_skipped += 1
            # optax lets it through past this point; raising avoids a silent nan run.
            if self._nf_streak > MAX_CONSECUTIVE_NONFINITE:
                raise RuntimeError(
                    f"{self._nf_streak} consecutive updates had non-finite gradients "
                    f"(limit {MAX_CONSECUTIVE_NONFINITE}); refusing to continue."
                )
        else:
            self._nf_streak = 0
        mets["opt/nonfinite_grads"] = float(n_bad)  # non-finite gradient tensors this step
        mets["opt/grad_overflow"] = float(n_bad > 0)  # reference's name; 1 => update dropped
        mets["opt/nonfinite_tensors_total"] = float(self._nf_tensors)
        mets["opt/nonfinite_streak"] = float(self._nf_streak)
        mets["opt/updates_skipped"] = float(self._nf_skipped)
        if not n_bad:
            self._agc(self._named_params.values())  # clipping
            self._optimizer.step()  # update params
            # optax.apply_if_finite leaves the inner state, step count included, untouched.
            self._scheduler.step()  # increment scheduler
            if self.mpo:
                self._dual_optimizer.step()
                for param in self._dual_params:
                    param.data.clamp_(min=MPO_MIN_LOG_DUAL)
        self._optimizer.zero_grad(set_to_none=True)  # reset grads
        if self.mpo:
            self._dual_optimizer.zero_grad(set_to_none=True)
        mets["opt/lr"] = self._scheduler.get_lr()[0]
        if self._log_grads:
            updates = [(new - old) for (new, old) in zip(self._named_params.values(), old_params)]
            update_rms = tools.compute_rms(updates)
            params_rms = tools.compute_rms(self._named_params.values())
            mets["opt/param_rms"] = params_rms
            mets["opt/update_rms"] = update_rms
        metrics.update(mets)
        # update latent vectors in replay buffer
        replay_buffer.update(index, stoch.detach(), deter.detach())
        return metrics

    def _cal_grad(self, data, initial):
        """Compute gradients for one batch.

        Notes
        -----
        This function computes:
        1) World model loss (dynamics + representation)
        2) Optional representation loss variants (Dreamer, R2-Dreamer, InfoNCE, DreamerPro)
        3) Imagination rollouts for actor-critic updates
        4) Replay-based value learning
        """
        # data: dict of (B, T, *), initial: (stoch: (B, S, K), deter: (B, D))
        losses = {}
        metrics = {}
        B, T = data.shape

        # === World model: posterior rollout and KL losses ===
        # (B, T, E)
        embed = self.encoder(data)
        # (B, T, S, K), (B, T, D), (B, T, S, K)
        post_stoch, post_deter, post_logit = self.rssm.observe(embed, data["action"], initial, data["is_first"])
        # (B, T, S, K)
        _, prior_logit = self.rssm.prior(post_deter)
        dyn_loss, rep_loss = self.rssm.kl_loss(post_logit, prior_logit, self.kl_free)
        losses["dyn"] = torch.mean(dyn_loss)
        losses["rep"] = torch.mean(rep_loss)
        # === Representation / auxiliary losses ===
        # (B, T, F)
        feat = self.rssm.get_feat(post_stoch, post_deter)
        if self.rep_loss == "dreamer":
            recon_losses = {
                key: torch.mean(-dist.log_prob(data[key])) for key, dist in self.decoder(post_stoch, post_deter).items()
            }
            losses.update(recon_losses)
        elif self.rep_loss == "r2dreamer":
            # R2-Dreamer: Barlow Twins style redundancy reduction between latent features and encoder embeddings.
            # Flatten batch/time dims for a single cross-correlation matrix.
            # (B, T, F) -> (B*T, F)
            x1 = self.prj(feat[:, :].reshape(B * T, -1))
            # (B, T, E) -> (B*T, E)
            x2 = embed.reshape(B * T, -1).detach()  # this detach is important

            x1_norm = (x1 - x1.mean(0)) / (x1.std(0) + 1e-8)
            x2_norm = (x2 - x2.mean(0)) / (x2.std(0) + 1e-8)

            c = torch.mm(x1_norm.T, x2_norm) / (B * T)
            invariance_loss = (torch.diagonal(c) - 1.0).pow(2).sum()
            off_diag_mask = ~torch.eye(x1.shape[-1], dtype=torch.bool, device=x1.device)
            redundancy_loss = c[off_diag_mask].pow(2).sum()
            losses["barlow"] = invariance_loss + self.barlow_lambd * redundancy_loss
        elif self.rep_loss == "infonce":
            # Contrastive (InfoNCE) objective between projected latent features and encoder embeddings.
            # (B, T, F) -> (B*T, F)
            x1 = self.prj(feat[:, :].reshape(B * T, -1))
            # (B, T, E) -> (B*T, E)
            x2 = embed.reshape(B * T, -1).detach()  # this detach is important
            logits = torch.matmul(x1, x2.T)
            norm_logits = logits - torch.max(logits, 1)[0][:, None]
            labels = torch.arange(norm_logits.shape[0]).long().to(self.device)
            losses["infonce"] = torch.nn.functional.cross_entropy(norm_logits, labels)
        elif self.rep_loss == "dreamerpro":
            # DreamerPro uses augmentation + EMA targets + Sinkhorn assignment.
            with torch.no_grad():
                data_aug = self.augment_data(data)
                initial_aug = (
                    # (B, ...) -> (2B, ...)
                    torch.cat([initial[0], initial[0]], dim=0),
                    torch.cat([initial[1], initial[1]], dim=0),
                )
                ema_proj = self.ema_proj(data_aug)

            embed_aug = self.encoder(data_aug)
            post_stoch_aug, post_deter_aug, _ = self.rssm.observe(
                embed_aug, data_aug["action"], initial_aug, data_aug["is_first"]
            )
            proto_losses = self.proto_loss(post_stoch_aug, post_deter_aug, embed_aug, ema_proj)
            losses.update(proto_losses)
        else:
            raise NotImplementedError

        # reward and continue
        losses["rew"] = torch.mean(-self.reward(feat).log_prob(to_f32(data["reward"])))
        cont = 1.0 - to_f32(data["is_terminal"])
        losses["con"] = torch.mean(-self.cont(feat).log_prob(cont))
        if self.knn_form == "occupancy":
            losses["survival"] = self._survival_loss(feat, data, metrics)
        if self.intrinsic == "knn" and self.knn_space.space == "proj_learned":
            # feat_t with a_t (stored with o_{t+1}) predicts o_{t+1}
            obs = torch.cat([data[k] for k in self.encoder.mlp_shapes], -1)
            losses["knn_pred"] = self.knn_space.loss(feat[:, :-1], data["action"][:, 1:], obs[:, 1:])
        if self.intrinsic == "knn" and self.knn_source == "head":
            target = self._knn_reward(feat, None)  # among the replay posteriors of the batch
            losses["knn_head"] = (self.knn_space.predict(feat) - target).pow(2).mean()
            metrics["knn_head_target"] = torch.mean(target)
        if "log_state" in data:
            state = to_f32(data["log_state"])
            err = (self.state_probe(feat.detach()).float() - state).pow(2)
            losses["probe"] = err.sum(-1).mean()
            # R^2 of the probe, pooled over the state dimensions (a per-dimension R^2 explodes while one barely varies)
            var = state.reshape(-1, state.shape[-1]).var(0).sum() + 1e-6
            metrics["probe/state_r2"] = 1 - err.sum(-1).mean() / var
        # log
        metrics["dyn_entropy"] = torch.mean(self.rssm.get_dist(prior_logit).entropy())
        metrics["rep_entropy"] = torch.mean(self.rssm.get_dist(post_logit).entropy())

        # === Imagination rollout for actor-critic ===
        # (B*T, S, K), (B*T, D)
        start = (
            post_stoch.reshape(-1, *post_stoch.shape[2:]).detach(),
            post_deter.reshape(-1, *post_deter.shape[2:]).detach(),
        )
        # (B, T, ...) -> (B*T, ...)
        imag_feat, imag_action = self._imagine(start, self.imag_horizon + 1)
        imag_feat, imag_action = imag_feat.detach(), imag_action.detach()

        bonus_mean = 0.0
        bonus_ref = {"imag": imag_feat, "replay": feat}.get(self.knn_reference)
        if self.knn_reference == "target":
            bonus_ref = self._knn_keys
        # (B*T, T_imag, 1)
        if self.intrinsic == "knn":
            if self.knn_source == "head":
                with torch.no_grad():
                    bonus = self.knn_space.predict(imag_feat)
            else:
                bonus = self._knn_reward(imag_feat, None if self.knn_reference == "imag" else bonus_ref)
            metrics["knn_reward"] = torch.mean(bonus[:, 1:])  # the lambda return skips step 0
            if self.knn_center:
                bonus_mean = bonus.mean()
                bonus = bonus - bonus_mean
            imag_reward = self.knn_scale * bonus
            if self.task_scale:
                imag_reward = imag_reward + self.task_scale * self._frozen_reward(imag_feat).mode()
            if self.knn_form == "occupancy":  # the chain's reward: (r - rho_k + beta (-log nu_k - H_k)) / L_k
                imag_reward = (imag_reward - self.task_scale * self._chain_rho) / self._chain_l
        else:
            imag_reward = self._frozen_reward(imag_feat).mode()
        # (B*T, T_imag, 1)  probability of continuation
        imag_cont = self._frozen_cont(imag_feat).mean
        # (B*T, T_imag, 1)
        imag_value = self._frozen_value(imag_feat).mode()
        imag_slow_value = self._frozen_slow_value(imag_feat).mode()
        disc = 1 - 1 / self.horizon
        # (B*T, T_imag, 1)
        weight = torch.cumprod(imag_cont * disc, dim=1)
        last = torch.zeros_like(imag_cont)
        term = 1 - imag_cont
        ret = self._lambda_return(
            last, term, imag_reward, imag_value, imag_value, disc, self.lamb
        )  # (B*T, T_imag-1, 1)
        ret_offset, ret_scale = self.return_ema(ret)
        # (B*T, T_imag-1, 1)
        adv = (ret - imag_value[:, :-1]) / ret_scale
        if self.knn_form == "occupancy" and self.knn_actor_length:
            # the mirror step's gradient is (1/L_k) grad A: 1/L_k is a constant of the step, i.e. a step size. Undo it
            # for the actor, so that ret_scale = max(1, range) does not leave the advantages O(1/L_k) against the KL
            # and entropy weights; the critic keeps the chain's reward scale
            adv = adv * self._chain_l

        policy = self.actor(imag_feat)
        # (B*T, T_imag-1, 1)
        logpi = policy.log_prob(imag_action)[:, :-1].unsqueeze(-1)
        entropy = policy.entropy()[:, :-1].unsqueeze(-1)
        if self.mpo:
            losses["policy"], losses["mpo_dual"] = self._mpo_losses(
                imag_feat[:, :-1], weight[:, :-1], bonus_ref, bonus_mean, disc, metrics
            )
        elif self.ppo:
            losses["policy"] = self._ppo_loss(imag_feat, imag_action, policy, logpi, entropy, adv, weight, metrics)
        else:
            losses["policy"] = torch.mean(
                weight[:, :-1].detach() * -(logpi * adv.detach() + self.act_entropy * entropy)
            )

        imag_value_dist = self.value(imag_feat)
        # (B*T, T_imag, 1)
        tar_padded = torch.cat([ret, 0 * ret[:, -1:]], 1)
        losses["value"] = torch.mean(
            weight[:, :-1].detach()
            * (-imag_value_dist.log_prob(tar_padded.detach()) - imag_value_dist.log_prob(imag_slow_value.detach()))[
                :, :-1
            ].unsqueeze(-1)
        )
        # log
        ret_normed = (ret - ret_offset) / ret_scale
        metrics["ret"] = torch.mean(ret_normed)
        metrics["ret_005"] = self.return_ema.ema_vals[0]
        metrics["ret_095"] = self.return_ema.ema_vals[1]
        metrics["adv"] = torch.mean(adv)
        metrics["adv_std"] = torch.std(adv)
        metrics["con"] = torch.mean(imag_cont)
        metrics["rew"] = torch.mean(imag_reward)
        metrics["val"] = torch.mean(imag_value)
        metrics["tar"] = torch.mean(ret)
        metrics["slowval"] = torch.mean(imag_slow_value)
        metrics["weight"] = torch.mean(weight)
        metrics["action_entropy"] = torch.mean(entropy)
        metrics.update(tools.tensorstats(imag_action, "action"))

        # === Replay-based value learning (keep gradients through world model) ===
        if self.intrinsic == "knn" and self.knn_replay_value == "off" and not self.task_scale:
            return self._finish(losses, metrics, post_stoch, post_deter)
        last, term, reward = (
            to_f32(data["is_last"]),
            to_f32(data["is_terminal"]),
            to_f32(data["reward"]),
        )
        feat = self.rssm.get_feat(post_stoch, post_deter)
        if self.intrinsic == "knn":
            reward = self.task_scale * reward
            if self.knn_form == "occupancy":  # the chain's reward, as in imagination, so the critic sees one reward
                bonus = self._knn_reward(feat, self._knn_keys)
                metrics["knn_reward_replay"] = torch.mean(bonus)
                reward = (reward - self.task_scale * self._chain_rho + self.knn_scale * bonus) / self._chain_l
            elif self.knn_replay_value == "knn":  # kNN rewards of the replay posteriors among themselves
                bonus = self._knn_reward(feat, None)
                metrics["knn_reward_replay"] = torch.mean(bonus)
                if self.knn_center:
                    bonus = bonus - bonus.mean()
                reward = reward + self.knn_scale * bonus
        boot = ret[:, 0].reshape(B, T, 1)
        value = self._frozen_value(feat).mode()
        slow_value = self._frozen_slow_value(feat).mode()
        disc = 1 - 1 / self.horizon
        weight = 1.0 - last
        ret = self._lambda_return(last, term, reward, value, boot, disc, self.lamb)
        ret_padded = torch.cat([ret, 0 * ret[:, -1:]], 1)

        # Keep this attached to the world model so gradients can flow through
        value_dist = self.value(feat)
        losses["repval"] = torch.mean(
            weight[:, :-1]
            * (-value_dist.log_prob(ret_padded.detach()) - value_dist.log_prob(slow_value.detach()))[:, :-1].unsqueeze(
                -1
            )
        )
        # log
        metrics.update(tools.tensorstats(ret, "ret_replay"))
        metrics.update(tools.tensorstats(value, "value_replay"))
        metrics.update(tools.tensorstats(slow_value, "slow_value_replay"))
        return self._finish(losses, metrics, post_stoch, post_deter)

    def _finish(self, losses, metrics, post_stoch, post_deter):
        total_loss = sum([v * self._loss_scales[k] for k, v in losses.items()])
        total_loss.backward()

        metrics.update({f"loss/{name}": loss for name, loss in losses.items()})
        metrics.update({"opt/loss": total_loss})
        return (post_stoch, post_deter), metrics

    def _survival_loss(self, feat, data, metrics):
        """TD loss of the survival critic on the replayed posteriors, with the real termination flags.

        Z(s_t) <- disc (1 - term_{t+1}) (1 + Z_slow(s_{t+1})), except where s_{t+1} starts a new episode. The sum and
        count of 1 + Z(s_0) over the batch's start states go to `update`, which keeps their running mean.
        """
        # (B, T, F) -> (B, T, 1)
        z = self.survival(feat)
        term = to_f32(data["is_terminal"]).reshape(z.shape)
        first = to_f32(data["is_first"]).reshape(z.shape)
        with torch.no_grad():
            z_next = self._slow_survival(feat[:, 1:])
        metrics["survival/start_sum"] = (first * (1 + z.detach())).sum()
        metrics["survival/start_count"] = first.sum()
        metrics["survival/z_mean"] = z.detach().mean()
        metrics["survival/terminal"] = term.mean()
        return intrinsic.survival_td_loss(
            z[:, :-1], z_next, term[:, 1:], first[:, 1:], 1 - 1 / self.horizon, self.survival.z_max
        )

    def _ppo_loss(self, imag_feat, imag_action, policy, logpi, entropy, adv, weight, metrics):
        """Policy loss on the target policy's imagined rollouts, with the likelihood ratio rho = pi / pi_k.

        ppo: the clipped surrogate min(rho A, clip(rho, 1 - clip, 1 + clip) A).
        mdpo: rho A - kl * KL(pi || pi_k), in closed form for the Gaussian policies (on-policy MDPO, Tomar et
        al. 2022, with a fixed step size). Both keep REINFORCE's entropy term. At pi = pi_k the gradient of rho A
        is REINFORCE's.
        """
        # (B*T, T_imag-1, 1)
        with torch.no_grad():
            target = self._target_actor(imag_feat)
            logpi_k = target.log_prob(imag_action)[:, :-1].unsqueeze(-1)
        ratio = torch.exp(logpi.float() - logpi_k.float())
        adv = adv.detach()
        if self.ppo == "ppo":
            surrogate = torch.minimum(ratio * adv, ratio.clamp(1 - self.ppo_clip, 1 + self.ppo_clip) * adv)
            penalty = 0.0
        else:
            surrogate = ratio * adv
            kl = torch.distributions.kl_divergence(policy, target)[:, :-1].unsqueeze(-1)
            penalty = self.ppo_kl * kl
            metrics["ppo/kl"] = kl.mean().detach()
        metrics["ppo/ratio_mean"] = ratio.mean().detach()
        metrics["ppo/ratio_max"] = ratio.max().detach()
        metrics["ppo/clipfrac"] = ((ratio - 1).abs() > self.ppo_clip).float().mean()
        return torch.mean(weight[:, :-1].detach() * (penalty - surrogate - self.act_entropy * entropy))

    def _mpo_losses(self, feat, weight, bonus_ref, bonus_mean, disc, metrics):
        """MPO's E- and M-step (mpo.py) on a random subset of the imagined states: the policy loss and the duals' loss.

        Decoupled KL constraints on the mean and the standard deviation, per action dimension. The actions are
        sampled from the target policy and scored by `_mpo_q`. There is no action penalty: the mean is bounded.
        """
        # (B*T, T_imag-1, F), (B*T, T_imag-1, 1) -> (N, F), (N,)
        feat, weight = feat.reshape(-1, feat.shape[-1]), weight.reshape(-1)
        # m >= n would crash Inductor's randperm-index pattern, as in intrinsic.knn_reward
        assert feat.shape[0] > self.mpo_states, feat.shape
        idx = torch.randperm(feat.shape[0], device=feat.device)[: self.mpo_states]
        feat, weight = feat[idx], weight[idx]
        weight = (weight / (weight.mean() + MPO_FLOAT_EPSILON)).detach()
        with torch.no_grad():
            target = self._target_actor(feat).base_dist
            # (K, N, A)
            action = target.sample((self.mpo_samples,))
            # (K, N)
            q = self._mpo_q(feat, action, bonus_ref, bonus_mean, disc)
        online = self.actor(feat).base_dist
        with autocast(device_type=self.device.type, enabled=False):
            log_k = math.log(self.mpo_samples)
            eta = F.softplus(self.log_eta) + MPO_FLOAT_EPSILON
            # (K, N)
            improved = F.softmax(q / eta.detach(), dim=0)
            dual_eta = eta * torch.mean(weight * (self.mpo_eps_eta + torch.logsumexp(q / eta, dim=0) - log_k))
            alpha_mean = F.softplus(self.log_alpha_mean) + MPO_FLOAT_EPSILON
            alpha_std = F.softplus(self.log_alpha_std) + MPO_FLOAT_EPSILON

            dist_mean = torch.distributions.Normal(online.loc, target.scale)
            dist_std = torch.distributions.Normal(target.loc, online.scale)
            # (N,)
            nll = -torch.sum(improved * (dist_mean.log_prob(action) + dist_std.log_prob(action)).sum(-1), dim=0)
            # (N, A)
            kl_mean = torch.distributions.kl_divergence(target, dist_mean)
            kl_std = torch.distributions.kl_divergence(target, dist_std)
            w = weight[:, None]
            penalty = (w * (alpha_mean.detach() * kl_mean + alpha_std.detach() * kl_std)).sum(-1).mean()
            policy = (weight * nll).mean() + penalty
            if self.mpo_act_entropy:  # entropy of the online Gaussian, as REINFORCE's act_entropy term
                policy = policy - self.mpo_act_entropy * (weight * online.entropy().sum(-1)).mean()
            dual_alpha = (w * alpha_mean * (self.mpo_eps_mean - kl_mean.detach())).sum(-1).mean()
            dual_alpha = dual_alpha + (w * alpha_std * (self.mpo_eps_std - kl_std.detach())).sum(-1).mean()
        metrics["mpo/eta"] = eta.mean().detach()
        metrics["mpo/alpha_mean"] = alpha_mean.mean().detach()
        metrics["mpo/alpha_std"] = alpha_std.mean().detach()
        metrics["mpo/kl_mean"] = kl_mean.sum(-1).mean().detach()
        metrics["mpo/kl_std"] = kl_std.sum(-1).mean().detach()
        metrics["mpo/q_mean"] = q.mean()
        metrics["mpo/q_std_actions"] = q.std(0).mean()  # spread across the sampled actions of a state
        # effective share of the samples that the E-step keeps
        metrics["mpo/ess"] = torch.mean(1 / improved.pow(2).sum(0)) / self.mpo_samples
        return policy, dual_eta + dual_alpha

    @torch.no_grad()
    def _mpo_q(self, feat, action, bonus_ref, bonus_mean, disc):
        """Q(s, a) = r(s') + disc * cont(s') * V(s'), one step of the prior, as the critic only has V(s).

        s' is one sample of the prior; the reward at s' is the one the lambda return credits to the action at s.
        """
        # (N, F), (K, N, A) -> (K, N)
        K, N = action.shape[:2]
        size = self.rssm._deter
        feat = feat.expand(K, N, -1).reshape(K * N, -1)
        stoch = feat[..., :-size].reshape(K * N, self.rssm._stoch, self.rssm._discrete)
        stoch, deter = self._frozen_rssm.img_step(stoch, feat[..., -size:], action.reshape(K * N, -1))
        next_feat = self._frozen_rssm.get_feat(stoch, deter)
        if self.intrinsic == "knn":
            if self.knn_source == "head":
                bonus = self.knn_space.predict(next_feat)
            else:
                bonus = self._knn_reward(next_feat, bonus_ref)
            reward = self.knn_scale * (bonus - bonus_mean)
            if self.task_scale:
                reward = reward + self.task_scale * self._frozen_reward(next_feat).mode()
        else:
            reward = self._frozen_reward(next_feat).mode()
        q = reward + disc * self._frozen_cont(next_feat).mean * self._frozen_value(next_feat).mode()
        return to_f32(q).reshape(K, N)

    @torch.no_grad()
    def _knn_reward(self, feat, ref_feat):
        """kNN reward of each state in `feat` (*, F) -> (*, 1); neighbors among `ref_feat` or `feat` itself."""
        with autocast(device_type=self.device.type, enabled=False):
            z = self.knn_space(feat)
            ref = None if ref_feat is None else self.knn_space(ref_feat).reshape(-1, z.shape[-1])
            if self.knn_form == "occupancy":  # -log nu_k(s) - H(nu_k)
                r = intrinsic.knn_occupancy_reward(
                    z.reshape(-1, z.shape[-1]), ref, self._knn_key_log_rho, self.knn_k,
                    self._chain_dim if self.knn_dim == "intrinsic" else None,  # a tensor: no sync in the compiled step
                )
            else:
                r = intrinsic.knn_reward(
                    z.reshape(-1, z.shape[-1]), ref, self.knn_k, self.knn_c, self.knn_max_ref, self.knn_standardize
                )
        return r.reshape(*z.shape[:-1], 1)

    @torch.no_grad()
    def _imagine(self, start, imag_horizon):
        """Roll out the policy in latent space."""
        # (B, S, K), (B, D)
        feats = []
        actions = []
        stoch, deter = start
        for _ in range(imag_horizon):
            # (B, F)
            feat = self._frozen_rssm.get_feat(stoch, deter)
            # (B, A)
            action = (self._target_actor if self.target_policy else self._frozen_actor)(feat).rsample()
            # Append feat and its corresponding sampled action at the same time step.
            feats.append(feat)
            actions.append(action)
            stoch, deter = self._frozen_rssm.img_step(stoch, deter, action)

        # Stack along sequence dim T_imag.
        # (B, T_imag, F), (B, T_imag, A)
        return torch.stack(feats, dim=1), torch.stack(actions, dim=1)

    @torch.no_grad()
    def _lambda_return(self, last, term, reward, value, boot, disc, lamb):
        """
        lamb=1 means discounted Monte Carlo return.
        lamb=0 means fixed 1-step return.
        """
        assert last.shape == term.shape == reward.shape == value.shape == boot.shape
        live = (1 - to_f32(term))[:, 1:] * disc
        cont = (1 - to_f32(last))[:, 1:] * lamb
        interm = reward[:, 1:] + (1 - cont) * live * boot[:, 1:]
        out = [boot[:, -1]]
        for i in reversed(range(live.shape[1])):
            out.append(interm[:, i] + live[:, i] * cont[:, i] * out[-1])
        return torch.stack(list(reversed(out))[:-1], 1)

    @torch.no_grad()
    def preprocess(self, data):
        if "image" in data:
            data["image"] = to_f32(data["image"]) / 255.0
        return data

    @torch.no_grad()
    def augment_data(self, data):
        data_aug = {k: torch.cat([v, v], axis=0) for k, v in data.items()}
        # (B, T, H, W, C) -> (B, T, C, H, W)
        image = data_aug["image"].permute(0, 1, 4, 2, 3)
        data_aug["image"] = self.random_translate(
            image,
            self.aug_max_delta,
            same_across_time=self.aug_same_across_time,
            bilinear=self.aug_bilinear,
        )
        # (B, T, C, H, W) -> (B, T, H, W, C)
        data_aug["image"] = data_aug["image"].permute(0, 1, 3, 4, 2)
        return data_aug

    @torch.no_grad()
    def ema_proj(self, data):
        with torch.no_grad():
            embed = self._ema_encoder(data)
            proj = self._ema_obs_proj(embed)
        return F.normalize(proj, p=2, dim=-1)

    @torch.no_grad()
    def ema_update(self):
        prototypes = F.normalize(self._prototypes, p=2, dim=-1)
        self._prototypes.data.copy_(prototypes)
        if self._ema_updates % self.ema_update_every == 0:
            mix = self.ema_update_fraction if self._ema_updates > 0 else 1.0
            for s, d in zip(self.encoder.parameters(), self._ema_encoder.parameters()):
                d.data.copy_(mix * s.data + (1 - mix) * d.data)
            for s, d in zip(self.obs_proj.parameters(), self._ema_obs_proj.parameters()):
                d.data.copy_(mix * s.data + (1 - mix) * d.data)
        self._ema_updates += 1

    def sinkhorn(self, scores):
        """Sinkhorn-Knopp normalization.

        Notes
        -----
        Given a score matrix, we iteratively normalize rows and columns in log
        space so that the resulting assignment matrix is approximately doubly
        stochastic.
        """
        shape = scores.shape
        K = shape[0]
        scores = scores.reshape(-1)
        log_Q = F.log_softmax(scores / self.sinkhorn_eps, dim=0)
        log_Q = log_Q.reshape(K, -1)
        N = log_Q.shape[1]
        for _ in range(self.sinkhorn_iters):
            log_row_sums = torch.logsumexp(log_Q, dim=1, keepdim=True)
            log_Q = log_Q - log_row_sums - math.log(K)
            log_col_sums = torch.logsumexp(log_Q, dim=0, keepdim=True)
            log_Q = log_Q - log_col_sums - math.log(N)
        log_Q = log_Q + math.log(N)
        Q = torch.exp(log_Q)
        return Q.reshape(shape)

    def proto_loss(self, post_stoch, post_deter, embed, ema_proj):
        prototypes = F.normalize(self._prototypes, p=2, dim=-1)

        obs_proj = self.obs_proj(embed)
        obs_norm = torch.norm(obs_proj, dim=-1)
        obs_proj = F.normalize(obs_proj, p=2, dim=-1)

        B, T = obs_proj.shape[:2]
        # (B, T, P) -> (B*T, P)
        obs_proj = obs_proj.reshape(B * T, -1)
        obs_scores = torch.matmul(obs_proj, prototypes.T)
        # (B*T, K) -> (B, T, K) -> (K, B, T)
        obs_scores = obs_scores.reshape(B, T, -1).permute(2, 0, 1)
        obs_scores = obs_scores[:, :, self.warm_up :]
        obs_logits = F.log_softmax(obs_scores / self.temperature, dim=0)
        obs_logits_1, obs_logits_2 = torch.chunk(obs_logits, 2, dim=1)

        # (B, T, P) -> (B*T, P)
        ema_proj = ema_proj.reshape(B * T, -1)
        ema_scores = torch.matmul(ema_proj, prototypes.T)
        # (B*T, K) -> (B, T, K) -> (K, B, T)
        ema_scores = ema_scores.reshape(B, T, -1).permute(2, 0, 1)
        ema_scores = ema_scores[:, :, self.warm_up :]
        ema_scores_1, ema_scores_2 = torch.chunk(ema_scores, 2, dim=1)

        with torch.no_grad():
            ema_targets_1 = self.sinkhorn(ema_scores_1)
            ema_targets_2 = self.sinkhorn(ema_scores_2)
        ema_targets = torch.cat([ema_targets_1, ema_targets_2], dim=1)

        feat = self.rssm.get_feat(post_stoch, post_deter)
        feat_proj = self.feat_proj(feat)
        feat_norm = torch.norm(feat_proj, dim=-1)
        feat_proj = F.normalize(feat_proj, p=2, dim=-1)

        # (B, T, P) -> (B*T, P)
        feat_proj = feat_proj.reshape(B * T, -1)
        feat_scores = torch.matmul(feat_proj, prototypes.T)
        # (B*T, K) -> (B, T, K) -> (K, B, T)
        feat_scores = feat_scores.reshape(B, T, -1).permute(2, 0, 1)
        feat_scores = feat_scores[:, :, self.warm_up :]
        feat_logits = F.log_softmax(feat_scores / self.temperature, dim=0)

        swav_loss = -0.5 * torch.mean(torch.sum(ema_targets_2 * obs_logits_1, dim=0)) - 0.5 * torch.mean(
            torch.sum(ema_targets_1 * obs_logits_2, dim=0)
        )
        temp_loss = -torch.mean(torch.sum(ema_targets * feat_logits, dim=0))
        norm_loss = torch.mean(torch.square(obs_norm - 1)) + torch.mean(torch.square(feat_norm - 1))

        return {
            "swav": swav_loss,
            "temp": temp_loss,
            "norm": norm_loss,
        }

    @torch.no_grad()
    def random_translate(self, x, max_delta, same_across_time=False, bilinear=False):
        B, T, C, H, W = x.shape
        x_flat = x.reshape(B * T, C, H, W)
        pad = int(max_delta)

        # Pad
        x_padded = F.pad(x_flat, (pad, pad, pad, pad), "replicate")
        h_padded, w_padded = H + 2 * pad, W + 2 * pad

        # Create base grid
        eps_h = 1.0 / h_padded
        eps_w = 1.0 / w_padded
        arange_h = torch.linspace(-1.0 + eps_h, 1.0 - eps_h, h_padded, device=x.device, dtype=x.dtype)[:H]
        arange_w = torch.linspace(-1.0 + eps_w, 1.0 - eps_w, w_padded, device=x.device, dtype=x.dtype)[:W]
        arange_h = arange_h.unsqueeze(1).repeat(1, W).unsqueeze(2)
        arange_w = arange_w.unsqueeze(0).repeat(H, 1).unsqueeze(2)
        base_grid = torch.cat([arange_w, arange_h], dim=2)
        base_grid = base_grid.unsqueeze(0).repeat(B * T, 1, 1, 1)

        # Create shift
        if same_across_time:
            shift = torch.randint(0, 2 * pad + 1, size=(B, 1, 1, 1, 2), device=x.device, dtype=x.dtype)
            shift = shift.repeat(1, T, 1, 1, 1).reshape(B * T, 1, 1, 2)
        else:
            shift = torch.randint(0, 2 * pad + 1, size=(B * T, 1, 1, 2), device=x.device, dtype=x.dtype)

        shift = shift * 2.0 / torch.tensor([w_padded, h_padded], device=x.device, dtype=x.dtype)

        # Apply shift and sample
        grid = base_grid + shift
        mode = "bilinear" if bilinear else "nearest"
        x_translated = F.grid_sample(x_padded, grid, mode=mode, padding_mode="zeros", align_corners=False)

        return x_translated.reshape(B, T, C, H, W)
