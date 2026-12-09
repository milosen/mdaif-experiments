"""Reproduces the gridworld figure of "Episodic Active Inference"."""
import hashlib
import itertools
import json
import os
from dataclasses import dataclass, asdict

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.size": 22,
    "axes.titlesize": 21,
    "axes.labelsize": 20,
    "legend.fontsize": 18,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "figure.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

TINY = 1e-12
TILES_PER_STATE = 15
ACTIONS = 4
OUTPUT_DIR = "out"
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
STUDENT_T_95_FOUR_DOF = 2.776


# --------------------------------------------------------------------------- #
#  configuration                                                               #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ConvergenceConfig:
    grid_side: int = 5
    start_state: int = 0
    horizon: int = 12
    iterations: int = 100
    step_size: float = 0.05
    preference_sharpness: float = 0.5

    @property
    def n_states(self):
        return self.grid_side ** 2

    @property
    def goal_state(self):
        return self.n_states - 1

    @property
    def snapshot_times(self):
        return [0, self.horizon // 4, self.horizon // 2,
                3 * self.horizon // 4, self.horizon]


@dataclass(frozen=True)
class ModelLearningConfig:
    grid_side: int = 10
    start_state: int = 0
    horizon: int = 25
    planning_iterations: int = 120
    step_size: float = 0.05
    rounds: int = 20
    episodes_per_round: int = 5
    dirichlet_prior: float = 1e-3
    slip_probability: float = 0.05
    emission_ambiguity: float = 0.05
    start_state_floor: float = 1e-3
    seeds: tuple = (0, 1, 2, 3, 4)

    @property
    def n_states(self):
        return self.grid_side ** 2

    @property
    def goal_state(self):
        return self.n_states - 1

    @property
    def ambiguous_state(self):
        centre = self.grid_side // 2
        return centre * self.grid_side + centre

    @property
    def environment_steps(self):
        return np.arange(self.rounds + 1) * self.episodes_per_round * self.horizon

    @property
    def uninformed_error(self):
        return (self.n_states - 1) / self.n_states

    def start_distribution(self):
        """Concentrated on the start state, floored so that every rho_t(s) > 0."""
        distribution = np.full(self.n_states,
                               self.start_state_floor / (self.n_states - 1))
        distribution[self.start_state] = 1.0 - self.start_state_floor
        return distribution


@dataclass(frozen=True)
class Planner:
    key: str
    label: str
    colour: str
    line_style: str
    myopic_lookahead: int = 0
    myopic_samples: int = 0

    @property
    def is_myopic(self):
        return self.myopic_lookahead > 0


MD_AIF = Planner("mdaif", "Finite VMD", "tab:blue", "o-")
REWARD_ONLY_RL = Planner("rl", r"RL", "tab:red", "s--")
EFE_GRADIENT_DESCENT = Planner("grad", r"EFE grad.\ descent", "tab:orange", "^-.")
MYOPIC_AIF_EXACT = Planner("aif3", r"AIF ($T{=}3$)", "tab:purple", "D:",
                           myopic_lookahead=3)
MYOPIC_AIF_SAMPLED = Planner("aif5", r"AIF ($T{=}5$, MC)", "tab:brown", "v-",
                             myopic_lookahead=5, myopic_samples=100)

MODEL_LEARNING_PLANNERS = (MD_AIF, REWARD_ONLY_RL, EFE_GRADIENT_DESCENT,
                           MYOPIC_AIF_EXACT, MYOPIC_AIF_SAMPLED)
CONVERGENCE_PLANNERS = (MD_AIF, REWARD_ONLY_RL, EFE_GRADIENT_DESCENT)


# --------------------------------------------------------------------------- #
#  numerics                                                                    #
# --------------------------------------------------------------------------- #
def softmax(values, axis=-1):
    weights = np.exp(values - values.max(axis=axis, keepdims=True))
    return weights / weights.sum(axis=axis, keepdims=True)


def normalised(values, axis=-1):
    return values / (values.sum(axis=axis, keepdims=True) + TINY)


def safe_log(values):
    return np.log(np.clip(values, TINY, None))


# --------------------------------------------------------------------------- #
#  environment                                                                 #
# --------------------------------------------------------------------------- #
def deterministic_grid_kernel(grid_side):
    """p(s'|s,a) for LEFT, RIGHT, UP, DOWN; wall collisions leave the state put."""
    moves = [(0, -1), (0, 1), (-1, 0), (1, 0)]
    n_states = grid_side ** 2
    kernel = np.zeros((n_states, len(moves), n_states))
    for state in range(n_states):
        row, column = divmod(state, grid_side)
        for action, (row_step, column_step) in enumerate(moves):
            next_row, next_column = row + row_step, column + column_step
            inside = 0 <= next_row < grid_side and 0 <= next_column < grid_side
            next_state = next_row * grid_side + next_column if inside else state
            kernel[state, action, next_state] = 1.0
    return kernel


def slippery_grid_kernel(grid_side, slip_probability):
    """With probability `slip_probability` the action is replaced by a uniform draw."""
    intended = deterministic_grid_kernel(grid_side)
    slipped = intended.mean(axis=1, keepdims=True)
    return (1.0 - slip_probability) * intended + slip_probability * slipped


def grid_adjacency(grid_side):
    n_states = grid_side ** 2
    adjacency = np.zeros((n_states, n_states), dtype=int)
    for state in range(n_states):
        row, column = divmod(state, grid_side)
        if column + 1 < grid_side:
            adjacency[state, state + 1] = adjacency[state + 1, state] = 1
        if row + 1 < grid_side:
            adjacency[state, state + grid_side] = adjacency[state + grid_side, state] = 1
    return adjacency


def emission_ambiguous_at(grid_side, ambiguity, ambiguous_states):
    """E(o|s): the named states spread mass over neighbours, every other emits exactly.

    No floor is added. A floor would be applied before normalisation, so on S
    states even 1e-3 leaks S*1e-3 of every row uniformly across the grid, which
    is a long-range confusion unrelated to the intended local ambiguity.
    """
    n_states = grid_side ** 2
    adjacency = grid_adjacency(grid_side)
    emission = np.zeros((n_states, n_states))
    for state in range(n_states):
        neighbours = np.flatnonzero(adjacency[state])
        if state in set(ambiguous_states) and len(neighbours):
            emission[state, state] = 1.0 - ambiguity
            emission[state, neighbours] += ambiguity / len(neighbours)
        else:
            emission[state, state] = 1.0
    return normalised(emission)


def state_observation_ambiguity(emission):
    """ell(s) = E_{o~E(.|s)}[-log nu(s|o) - log E(o|s)], the EFE's linear cost."""
    n_states = emission.shape[0]
    uniform_prior = np.full(n_states, 1.0 / n_states)
    recognition = normalised(emission * uniform_prior[:, None], axis=0)
    return (emission * (-safe_log(recognition.T) - safe_log(emission))).sum(1)


def manhattan_log_preference(grid_side, goal_state, sharpness):
    goal_row, goal_column = divmod(goal_state, grid_side)
    distance = np.array([abs(s // grid_side - goal_row) + abs(s % grid_side - goal_column)
                         for s in range(grid_side ** 2)], float)
    log_preference = -sharpness * distance
    return log_preference - safe_log(np.exp(log_preference).sum())


# --------------------------------------------------------------------------- #
#  planners                                                                    #
# --------------------------------------------------------------------------- #
def occupancy_under(policy, kernel, start_distribution, horizon):
    occupancy = np.zeros((horizon + 1, kernel.shape[0]))
    occupancy[0] = start_distribution
    for t in range(horizon):
        occupancy[t + 1] = np.einsum("sa,sax->x",
                                     occupancy[t][:, None] * policy[t], kernel)
    return occupancy


def expected_free_energy(occupancy, ambiguity_cost):
    return float(np.sum(occupancy * (ambiguity_cost[None] + safe_log(occupancy))))


def mirror_descent_policy(kernel, start_distribution, log_preference, horizon,
                          iterations, step_size, use_novelty=True,
                          policy_floor=1e-3, initial_policy=None):
    """Algorithm 1: linearise the EFE, then soft-backup with an interleaved pass.

    Each iteration evaluates the whole prediction error -- preference and, when
    `use_novelty`, the epistemic term -- at the arrival state and transports it
    by p(.|s,a). The last local reward carries both t=T terms, so the backward
    recursion starts from V_H = 0. Dropping the novelty term gives the
    reward-only RL baseline, still mirror-regularised rather than un-regularised.
    """
    n_states, n_actions, _ = kernel.shape
    ambiguity_cost = -log_preference
    policy = (np.full((horizon + 1, n_states, n_actions), 1.0 / n_actions)
              if initial_policy is None else initial_policy.copy())
    occupancy = occupancy_under(policy, kernel, start_distribution, horizon)
    free_energy_history = []

    for _ in range(iterations):
        occupancy = occupancy_under(policy, kernel, start_distribution, horizon)
        free_energy_history.append(expected_free_energy(occupancy, ambiguity_cost))

        novelty = -safe_log(occupancy) - 1.0 if use_novelty else np.zeros_like(occupancy)
        local_reward = np.stack([
            np.einsum("sax,x->sa", kernel, -ambiguity_cost + novelty[t + 1])
            for t in range(horizon)])

        values = np.zeros((horizon + 1, n_states))
        updated_policy = policy.copy()
        for t in range(horizon - 1, -1, -1):
            action_values = local_reward[t] + np.einsum("sax,x->sa", kernel, values[t + 1])
            log_previous = safe_log(policy[t])
            stepped = softmax(log_previous + step_size * action_values, axis=-1)
            if policy_floor > 0:
                stepped = normalised(np.clip(stepped, policy_floor, None))
            updated_policy[t] = stepped
            divergence = safe_log(stepped) - log_previous
            values[t] = np.sum(stepped * (action_values - divergence / step_size), axis=-1)
        policy = updated_policy

    return policy, occupancy, np.array(free_energy_history)


def gradient_descent_policy(kernel, start_distribution, log_preference, horizon,
                            iterations, step_size, initial_logits=None):
    """Euclidean gradient descent on the EFE through softmax logits.

    Differentiates exactly through the occupancy recursion with a hand-derived
    adjoint -- no mirror map and no Q-function, giving O(1/sqrt(K)) against
    mirror descent's O(1/K).
    """
    n_states, n_actions, _ = kernel.shape
    ambiguity_cost = -log_preference
    logits = (np.zeros((horizon + 1, n_states, n_actions))
              if initial_logits is None else initial_logits.copy())
    free_energy_history = []

    for _ in range(iterations):
        policy = softmax(logits, axis=-1)
        occupancy = occupancy_under(policy, kernel, start_distribution, horizon)
        free_energy_history.append(expected_free_energy(occupancy, ambiguity_cost))

        occupancy_sensitivity = ambiguity_cost[None] + safe_log(occupancy) + 1.0
        adjoint = np.zeros((horizon + 2, n_states))
        for t in range(horizon, -1, -1):
            adjoint[t] = occupancy_sensitivity[t]
            if t < horizon:
                adjoint[t] += np.einsum("sax,x,sa->s", kernel, adjoint[t + 1], policy[t])

        logit_gradient = np.zeros_like(logits)
        for t in range(horizon):
            policy_gradient = (occupancy[t][:, None]
                               * np.einsum("sax,x->sa", kernel, adjoint[t + 1]))
            centred = policy_gradient - (policy_gradient * policy[t]).sum(-1, keepdims=True)
            logit_gradient[t] = policy[t] * centred

        logits -= step_size * logit_gradient

    return softmax(logits, axis=-1), logits, np.array(free_energy_history)


def myopic_aif_policy(kernel, ambiguity_cost, horizon, lookahead, n_samples, rng):
    """Da Costa (2020): score fixed action sequences by their lookahead EFE.

    Rolls the belief forward from every state in parallel over `lookahead` steps
    and scores each sequence by the same EFE the other planners minimise,
    truncated to the lookahead:
        G(seq|s) = sum_t <b_t, ell> + sum_t sum_s' b_t(s') log b_t(s'),
    i.e. the linear pragmatic/ambiguity cost plus the predicted-state lookahead_free_energy.
    The softmax over -G is marginalised to the first action and the resulting
    state-conditioned policy is held fixed over the whole horizon -- the baseline
    is myopic in its lookahead, not in the terms it scores. `n_samples=0`
    enumerates all sequences exactly.
    """
    n_states, n_actions, _ = kernel.shape
    if n_samples:
        sequences = rng.integers(0, n_actions, size=(n_samples, lookahead))
    else:
        sequences = np.array(list(itertools.product(range(n_actions), repeat=lookahead)))

    belief = np.eye(n_states)[None].repeat(len(sequences), axis=0)
    lookahead_free_energy = np.zeros((len(sequences), n_states))
    for step in range(lookahead):
        step_kernels = np.transpose(kernel[:, sequences[:, step], :], (1, 0, 2))
        belief = np.einsum("mks,mst->mkt", belief, step_kernels)
        lookahead_free_energy += (belief * safe_log(belief)).sum(-1)
        lookahead_free_energy += np.einsum("mks,s->mk", belief, ambiguity_cost)

    first_action = sequences[:, 0]
    log_policy = np.full((n_states, n_actions), -np.inf)
    for action in range(n_actions):
        scores = -lookahead_free_energy[first_action == action]
        if len(scores):
            peak = scores.max(0)
            log_policy[:, action] = peak + np.log(np.exp(scores - peak).sum(0))

    state_policy = normalised(np.exp(log_policy - log_policy.max(-1, keepdims=True)))
    return np.broadcast_to(state_policy[None], (horizon + 1, n_states, n_actions)).copy()


# --------------------------------------------------------------------------- #
#  closed loop                                                                 #
# --------------------------------------------------------------------------- #
def fit_kernel(counts, dirichlet_prior):
    return normalised(counts + dirichlet_prior)


def mean_total_variation(estimate, truth):
    return (0.5 * np.abs(estimate - truth).sum(-1)).mean()


def per_state_total_variation(estimate, truth):
    return (0.5 * np.abs(estimate - truth).sum(-1)).mean(1)


def collect_belief_weighted_counts(policy, true_kernel, emission, estimated_kernel,
                                   start_distribution, horizon, episodes, rng):
    """Roll out under partial observability, accumulating EM pairwise statistics.

    The agent never sees the state. It filters nu(s|o) ~ E(o|s) pred(s), acts
    through pi_t marginalised over that belief, and credits transitions with the
    joint pairwise posterior xi_t(s,s') ~ nu_t(s) p_hat(s'|s,a_t) E(o_{t+1}|s').
    Using xi_t rather than the outer product nu_t (x) nu_{t+1} preserves the
    coupling between consecutive states; the outer product destroys it by
    smearing mass onto pairs the kernel cannot connect.
    """
    n_states, n_actions, _ = true_kernel.shape
    counts = np.zeros((n_states, n_actions, n_states))

    for _ in range(episodes):
        state = int(rng.choice(n_states, p=start_distribution))
        prediction = start_distribution.copy()
        observation = rng.choice(n_states, p=emission[state])
        belief = normalised(emission[:, observation] * prediction)

        for t in range(horizon):
            action_probabilities = normalised(np.einsum("s,sa->a", belief, policy[t]))
            action = rng.choice(n_actions, p=action_probabilities)
            state = rng.choice(n_states, p=true_kernel[state, action])
            observation = rng.choice(n_states, p=emission[state])

            pairwise = (belief[:, None] * estimated_kernel[:, action, :]
                        * emission[:, observation][None, :])
            counts[:, action, :] += pairwise / (pairwise.sum() + TINY)

            prediction = np.einsum("s,sx->x", belief, estimated_kernel[:, action, :])
            belief = normalised(emission[:, observation] * prediction)

    return counts


@dataclass
class WarmStart:
    """Carried between planning steps so each round resumes where the last stopped."""
    policy: np.ndarray
    logits: np.ndarray


def advance_planner(planner, estimated_kernel, config, start_distribution,
                    log_preference, warm_start, myopic_rng):
    if planner.is_myopic:
        policy = myopic_aif_policy(estimated_kernel, -log_preference, config.horizon,
                                   planner.myopic_lookahead, planner.myopic_samples,
                                   myopic_rng)
        return policy, warm_start

    if planner is EFE_GRADIENT_DESCENT:
        policy, logits, _ = gradient_descent_policy(
            estimated_kernel, start_distribution, log_preference, config.horizon,
            iterations=1, step_size=config.step_size, initial_logits=warm_start.logits)
        return policy, WarmStart(warm_start.policy, logits)

    policy, _, _ = mirror_descent_policy(
        estimated_kernel, start_distribution, log_preference, config.horizon,
        iterations=1, step_size=config.step_size, use_novelty=(planner is MD_AIF),
        initial_policy=warm_start.policy)
    return policy, WarmStart(policy, warm_start.logits)


def run_model_learning(planner, config, true_kernel, emission, log_preference, seed):
    """Interleave planning, deployment and Dirichlet-MAP refitting for one seed."""
    n_states = config.n_states
    start_distribution = config.start_distribution()
    rollout_rng = np.random.default_rng(seed)
    myopic_rng = np.random.default_rng(1000 + seed)

    counts = np.zeros((n_states, ACTIONS, n_states))
    estimated_kernel = fit_kernel(counts, config.dirichlet_prior)
    warm_start = WarmStart(
        policy=np.full((config.horizon + 1, n_states, ACTIONS), 1.0 / ACTIONS),
        logits=np.zeros((config.horizon + 1, n_states, ACTIONS)))
    errors = [config.uninformed_error]

    policy = warm_start.policy
    for _ in range(config.rounds):
        for _ in range(config.planning_iterations):
            policy, warm_start = advance_planner(
                planner, estimated_kernel, config, start_distribution,
                log_preference, warm_start, myopic_rng)

        counts += collect_belief_weighted_counts(
            policy, true_kernel, emission, estimated_kernel, start_distribution,
            config.horizon, config.episodes_per_round, rollout_rng)
        estimated_kernel = fit_kernel(counts, config.dirichlet_prior)
        errors.append(mean_total_variation(estimated_kernel, true_kernel))

    return np.array(errors), per_state_total_variation(estimated_kernel, true_kernel)


@dataclass
class SeedSummary:
    curves: np.ndarray
    per_state: np.ndarray

    @property
    def mean(self):
        return self.curves.mean(0)

    @property
    def confidence_half_width(self):
        standard_error = self.curves.std(0, ddof=1) / np.sqrt(len(self.curves))
        return STUDENT_T_95_FOUR_DOF * standard_error


def run_model_learning_over_seeds(config):
    true_kernel = slippery_grid_kernel(config.grid_side, config.slip_probability)
    emission = emission_ambiguous_at(config.grid_side, config.emission_ambiguity,
                                     [config.ambiguous_state])
    log_preference = -state_observation_ambiguity(emission)

    summaries = {}
    for planner in MODEL_LEARNING_PLANNERS:
        print(f"   {planner.key} …")
        runs = [run_model_learning(planner, config, true_kernel, emission,
                                   log_preference, seed)
                for seed in config.seeds]
        summaries[planner] = SeedSummary(
            curves=np.stack([errors for errors, _ in runs]),
            per_state=np.stack([per_state for _, per_state in runs]).mean(0))
    return summaries


# --------------------------------------------------------------------------- #
#  convergence experiment                                                      #
# --------------------------------------------------------------------------- #
@dataclass
class ConvergenceResult:
    free_energy: dict
    occupancy_snapshots: dict


def run_convergence(config):
    kernel = deterministic_grid_kernel(config.grid_side)
    start_distribution = np.eye(config.n_states)[config.start_state]
    log_preference = manhattan_log_preference(config.grid_side, config.goal_state,
                                              config.preference_sharpness)
    shared = dict(kernel=kernel, start_distribution=start_distribution,
                  log_preference=log_preference, horizon=config.horizon,
                  iterations=config.iterations, step_size=config.step_size)

    _, novelty_occupancy, novelty_energy = mirror_descent_policy(**shared,
                                                                 use_novelty=True)
    _, reward_occupancy, reward_energy = mirror_descent_policy(**shared,
                                                               use_novelty=False)
    _, _, gradient_energy = gradient_descent_policy(**shared)

    def snapshots(occupancy):
        return [occupancy[t].reshape(config.grid_side, config.grid_side)
                for t in config.snapshot_times]

    return ConvergenceResult(
        free_energy={MD_AIF: novelty_energy,
                     REWARD_ONLY_RL: reward_energy,
                     EFE_GRADIENT_DESCENT: gradient_energy},
        occupancy_snapshots={MD_AIF: snapshots(novelty_occupancy),
                             REWARD_ONLY_RL: snapshots(reward_occupancy)})


# --------------------------------------------------------------------------- #
#  cache                                                                       #
# --------------------------------------------------------------------------- #
def cache_path(name, config):
    key = hashlib.md5(json.dumps(asdict(config), sort_keys=True,
                                 default=str).encode()).hexdigest()[:10]
    return os.path.join(CACHE_DIR, f"{name}_{key}.npz")


def load_cached(name, config):
    path = cache_path(name, config)
    if os.path.exists(path):
        print(f"  [cache hit]  {os.path.basename(path)}")
        return dict(np.load(path, allow_pickle=True))
    return None


def save_cached(name, config, arrays):
    os.makedirs(CACHE_DIR, exist_ok=True)
    np.savez(cache_path(name, config), **arrays)


def cached_convergence(config):
    cached = load_cached("convergence", config)
    if cached:
        return ConvergenceResult(
            free_energy={p: cached[f"energy_{p.key}"] for p in CONVERGENCE_PLANNERS},
            occupancy_snapshots={p: [cached[f"occupancy_{p.key}_{i}"] for i in range(5)]
                                 for p in (MD_AIF, REWARD_ONLY_RL)})

    result = run_convergence(config)
    save_cached("convergence", config, {
        **{f"energy_{p.key}": energy for p, energy in result.free_energy.items()},
        **{f"occupancy_{p.key}_{i}": snapshot
           for p, snaps in result.occupancy_snapshots.items()
           for i, snapshot in enumerate(snaps)}})
    return result


def cached_model_learning(config):
    cached = load_cached("model_learning", config)
    if cached:
        return {p: SeedSummary(curves=cached[f"curves_{p.key}"],
                               per_state=cached[f"per_state_{p.key}"])
                for p in MODEL_LEARNING_PLANNERS}

    summaries = run_model_learning_over_seeds(config)
    save_cached("model_learning", config, {
        **{f"curves_{p.key}": s.curves for p, s in summaries.items()},
        **{f"per_state_{p.key}": s.per_state for p, s in summaries.items()}})
    return summaries


# --------------------------------------------------------------------------- #
#  figure                                                                      #
# --------------------------------------------------------------------------- #
def plot_state_function(state_function, ax, cmap):
    enlarged = np.pad(np.repeat(np.repeat(state_function, TILES_PER_STATE, axis=0),
                                TILES_PER_STATE, axis=1), 1, mode="edge")
    image = ax.imshow(enlarged, cmap=cmap)
    ax.tick_params(axis="both", which="both", bottom=False, top=False,
                   left=False, right=False, labelbottom=False, labelleft=False)
    ax.set_facecolor("grey")
    return image


def mark_state(axis, grid_side, state, marker, colour):
    row, column = divmod(state, grid_side)
    centre = TILES_PER_STATE / 2
    axis.scatter([1 + TILES_PER_STATE * column + centre],
                 [1 + TILES_PER_STATE * row + centre],
                 marker=marker, c=colour, s=150, edgecolors="k",
                 linewidths=0.9, zorder=5)


def draw_convergence(axis, result, config):
    optimum = min(energy.min() for energy in result.free_energy.values())
    iterations = np.arange(1, config.iterations + 1)

    for planner in CONVERGENCE_PLANNERS:
        axis.plot(iterations, result.free_energy[planner] - optimum, lw=2,
                  ls=planner.line_style[1:] or "-", color=planner.colour,
                  label=planner.label)

    reference = (result.free_energy[MD_AIF][0] - optimum) / iterations
    axis.plot(iterations, reference, lw=1.5, ls=":", color="k", label=r"$O(1/k)$")
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel(r"iteration $k$")
    axis.set_ylabel(r"$\Gamma(\omega^k) - \Gamma^\star$")
    axis.set_title(r"\textbf{A}\quad\quad EFE convergence", loc="left", pad=30)


def draw_occupancy_snapshots(figure, axes_by_planner, result, config):
    peak = max(snapshot.max()
               for snapshots in result.occupancy_snapshots.values()
               for snapshot in snapshots)

    image = None
    for planner, axes in axes_by_planner.items():
        for axis, snapshot, time in zip(axes, result.occupancy_snapshots[planner],
                                        config.snapshot_times):
            image = plot_state_function(snapshot, ax=axis, cmap="Blues")
            image.set_clim(0, peak)
            mark_state(axis, config.grid_side, config.goal_state, "*", "gold")
            mark_state(axis, config.grid_side, config.start_state, "o", "white")
            axis.set_title(planner.label + r",\ $t=" + f"{time}$")

    every_axis = [axis for axes in axes_by_planner.values() for axis in axes]
    figure.colorbar(image, ax=every_axis, shrink=0.6, pad=0.02, label=r"$\mu_t(s)$")


def draw_model_error(axis, summaries, config):
    steps = config.environment_steps
    for planner in MODEL_LEARNING_PLANNERS:
        summary = summaries[planner]
        mean, half_width = summary.mean, summary.confidence_half_width
        axis.plot(steps, mean, planner.line_style, color=planner.colour, lw=2,
                  label=planner.label)
        axis.fill_between(steps, np.clip(mean - half_width, 1e-4, None),
                          mean + half_width, color=planner.colour, alpha=0.25, lw=0)

    axis.axhline(config.uninformed_error, color="grey", ls=":", lw=1.2)
    axis.text(steps[2], config.uninformed_error * 1.04, r"uniform prior",
              color="grey", fontsize=18, va="bottom")
    axis.set_yscale("log")
    axis.set_xlabel(r"environment steps")
    axis.set_ylabel(r"$\overline{\mathrm{TV}}(\hat{p},p^\star)$")
    axis.set_title(r"\textbf{B}\quad\quad model error", loc="left", pad=30)


def draw_per_state_error(figure, axes, summaries, config):
    peak = max(float(summaries[p].per_state.max()) for p in MODEL_LEARNING_PLANNERS)

    image = None
    for axis, planner in zip(axes, MODEL_LEARNING_PLANNERS):
        grid = summaries[planner].per_state.reshape(config.grid_side, config.grid_side)
        image = plot_state_function(grid, ax=axis, cmap="Reds")
        image.set_clim(0, max(peak, TINY))
        mark_state(axis, config.grid_side, config.goal_state, "*", "gold")
        mark_state(axis, config.grid_side, config.start_state, "o", "white")
        axis.set_title(planner.label)

    figure.colorbar(image, ax=axes, fraction=0.025, pad=0.02,
                    label=r"TV$(\hat{p},\,p^\star)$")


def draw_shared_legend(axis, source_axes):
    handles, labels = [], []
    for source in source_axes:
        for handle, label in zip(*source.get_legend_handles_labels()):
            if label not in labels:
                handles.append(handle)
                labels.append(label)
    axis.axis("off")
    axis.legend(handles, labels, frameon=False, fontsize=22, loc="center",
                ncol=len(labels), borderaxespad=0)


def build_figure(convergence, summaries, convergence_config, model_config):
    mosaic = [
        ["convergence", "mdaif0", "mdaif1", "mdaif2", "mdaif3", "mdaif4"],
        ["convergence", "rl0", "rl1", "rl2", "rl3", "rl4"],
        ["model_error", "state0", "state1", "state2", "state3", "state4"],
        ["legend"] * 6,
    ]
    figure, axes = plt.subplot_mosaic(
        mosaic, figsize=(24, 7.4), layout="constrained",
        width_ratios=[2.6, 1, 1, 1, 1, 1], height_ratios=[1, 1, 1, 0.25])

    draw_convergence(axes["convergence"], convergence, convergence_config)
    draw_occupancy_snapshots(
        figure,
        {MD_AIF: [axes[f"mdaif{i}"] for i in range(5)],
         REWARD_ONLY_RL: [axes[f"rl{i}"] for i in range(5)]},
        convergence, convergence_config)
    draw_model_error(axes["model_error"], summaries, model_config)
    draw_per_state_error(figure, [axes[f"state{i}"] for i in range(5)],
                         summaries, model_config)
    draw_shared_legend(axes["legend"], [axes["model_error"], axes["convergence"]])
    return figure


def print_final_errors(summaries):
    print("\nFinal model error, mean +/- 95% CI over seeds:")
    for planner in MODEL_LEARNING_PLANNERS:
        summary = summaries[planner]
        print(f"  {planner.key:8s} {summary.mean[-1]:.4f}"
              f" +/- {summary.confidence_half_width[-1]:.4f}")


def main():
    convergence_config = ConvergenceConfig()
    model_config = ModelLearningConfig()

    print("Running convergence experiment …")
    convergence = cached_convergence(convergence_config)

    print(f"Running model-learning experiment ({len(model_config.seeds)} seeds) …")
    summaries = cached_model_learning(model_config)

    figure = build_figure(convergence, summaries, convergence_config, model_config)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    figure.savefig(os.path.join(OUTPUT_DIR, "paper_figure.png"), dpi=150)
    figure.savefig(os.path.join(OUTPUT_DIR, "paper_figure.pdf"))

    print_final_errors(summaries)
    print(f"\nSaved {OUTPUT_DIR}/paper_figure.pdf and .png")


if __name__ == "__main__":
    main()
