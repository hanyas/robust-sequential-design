"""
SMC-based trajectory sampling for the BA-MDP formulation of robust
sequential experimental design.
"""

from __future__ import annotations

from functools import partial
from typing import Callable

from flax import nnx
import jax
from jax import Array
from jax import random
import jax.numpy as jnp
import optax

from rsed.inference.weights import effective_sample_size
from rsed.inference.weights import normalize_log_weights
from rsed.inference.weights import systematic_resampling
from rsed.policy import train_belief_gauss_policy
from rsed.policy import train_pooled_history_gauss_policy
from rsed.policy import train_recurrent_history_gauss_policy
from rsed.policy.belief import BeliefGaussPolicy
from rsed.policy.pooled import PooledHistoryGaussPolicy
from rsed.policy.types import RecurrentHistoryPolicy
from rsed.policy.utils import batch_data
from rsed.policy.utils import flatten_belief_triples
from rsed.policy.utils import flatten_pooled_triples
from rsed.types import BAMDPReward
from rsed.types import Belief
from rsed.types import BeliefDynamics
from rsed.types import BeliefInfo
from rsed.types import Cache
from rsed.types import History
from rsed.types import HistoryInfo
from rsed.types import Particles
from rsed.types import SMCBelief
from rsed.utils import append_tree
from rsed.utils import prepend_tree
from rsed.utils import tree_take


def resample_history(
    rng_key: Array,
    history: History,
    resample_fn: Callable,
    ess_threshold: float = 0.75,
) -> tuple[History, HistoryInfo]:
    """Adaptively resample history particles when ESS drops below threshold.

    Args:
        rng_key: Array
            Random key.
        history: History
            Current history particle cloud.
        resample_fn: Callable
            Resampling function.
        ess_threshold: float
            ESS fraction to trigger resampling. Setting this to ``0.0`` disables
            outer resampling entirely.

    Returns:
        tuple[History, HistoryInfo]
            Resampled history with ancestor indices recorded, and the
            pre-resample diagnostics for this step.
    """
    num_particles = history.log_weights.shape[0]
    ess = effective_sample_size(history.log_weights)
    should_resample = ess < ess_threshold * num_particles

    def do_resample(current: History) -> History:
        indices = resample_fn(rng_key, current.weights)
        weights = jnp.ones(num_particles) / num_particles
        log_weights = jnp.log(weights)
        return current._replace(
            particles=tree_take(current.particles, indices),
            log_weights=log_weights,
            weights=weights,
            ancestors=indices,
        )

    def no_resample(current: History) -> History:
        indices = jnp.arange(num_particles, dtype=jnp.int32)
        return current._replace(ancestors=indices)

    next_history = jax.lax.cond(should_resample, do_resample, no_resample, history)
    info = HistoryInfo(ess=ess, resampled=should_resample)
    return next_history, info


def smc_step(
    rng_key: Array,
    history: History,
    belief: SMCBelief,
    cache: Cache,
    alpha: float,
    policy: RecurrentHistoryPolicy,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    slew_rate: float,
    entropy_mult: float,
    ess_threshold: float,
    resample_fn: Callable,
    stochastic: bool,
    time_index: int,
) -> tuple[History, Cache, Belief, Array, HistoryInfo, BeliefInfo]:
    """A single BA-MDP SMC step.

    Accumulates the per-step log-evidence contribution
    ``log Z_t - log Z_{t-1} = logsumexp(log_w + log_inc) - logsumexp(log_w)``
    using the standard Del Moral estimator. ``history.log_weights`` is
    normalised on entry (see ``smc_for_bamdp`` / ``resample_history``), so
    ``logsumexp(history.log_weights) == 0`` by invariant.

    Args:
        rng_key: Array
            Random key.
        history: History
            Current history particle cloud.
        belief: SMCBelief
            Per-history-particle beliefs.
        cache: Cache
            Accumulated observation/design history buffers.
        alpha: float
            Robustness parameter in (0, 1). The per-step log-potential
            is ``log Psi_t = risk_param * g_t^alpha`` with
            ``risk_param = (alpha - 1) / alpha``.
        policy: RecurrentHistoryPolicy
            Recurrent design policy.
        dynamics: BeliefDynamics
            Belief-conditioned transition; ``dynamics.sample`` advances the
            state and ``dynamics.update_belief`` performs the IBIS step.
        reward_fn: BAMDPReward
            ``reward_fn(alpha, next_obs, belief, obs, design) -> g_t^alpha``.
        slew_rate: float
            Penalty on design changes.
        entropy_mult: float
            Per-step entropy bonus weight. Adds ``-entropy_mult * log_prob``
            to the log-weight increment when ``stochastic=True``; ignored
            otherwise.
        ess_threshold: float
            ESS threshold for history resampling. ``0.0`` disables resampling.
        resample_fn: Callable
            Resampling function for history particles.
        stochastic: bool
            If True, sample designs from the policy; otherwise use the
            deterministic mean.
        time_index: int
            Current time step (1-indexed for the kernel).

    Returns:
        tuple[History, Cache, SMCBelief, Array, HistoryInfo, BeliefInfo]
            Updated history, cache, belief, the scalar log-evidence
            increment for this step, and the per-step outer/inner SMC
            diagnostics.
    """
    risk_param = (alpha - 1.0) / alpha
    num_particles = history.log_weights.shape[0]

    rng_key, sub_key = random.split(rng_key)
    history, history_info = resample_history(
        rng_key=sub_key,
        history=history,
        resample_fn=resample_fn,
        ess_threshold=ess_threshold,
    )
    particles = history.particles
    ancestors = history.ancestors

    belief = tree_take(belief, ancestors)
    cache = Cache(
        observations=cache.observations[ancestors],
        designs=cache.designs[ancestors],
    )

    rng_key, sub_key = random.split(rng_key)
    if isinstance(policy, BeliefGaussPolicy):
        next_carry, design_sample, log_probs, design_mean = policy.sample_and_log_prob(
            rng_key=sub_key,
            belief=belief,
            observation=particles.observations,
        )
    elif isinstance(policy, PooledHistoryGaussPolicy):
        mask = (jnp.arange(cache.designs.shape[-2]) < (time_index - 1)).astype(cache.designs.dtype)
        next_carry, design_sample, log_probs, design_mean = policy.sample_and_log_prob(
            rng_key=sub_key,
            observations=cache.observations,
            designs=cache.designs,
            mask=mask,
        )
    else:
        next_carry, design_sample, log_probs, design_mean = policy.sample_and_log_prob(
            rng_key=sub_key,
            carry=particles.carry,
            observation=particles.observations,
            design=particles.designs,
        )
    designs = jax.lax.select(stochastic, design_sample, design_mean)
    log_probs = jax.lax.select(stochastic, log_probs, jnp.zeros_like(log_probs))

    rng_key, sub_key = random.split(rng_key)
    pred_keys = random.split(sub_key, num_particles)
    next_observations = dynamics.sample(
        rng_key=pred_keys,
        alpha=alpha,
        belief=belief,
        observation=particles.observations,
        design=designs,
    )

    rewards = reward_fn(
        alpha=alpha,
        next_observation=next_observations,
        belief=belief,
        observation=particles.observations,
        design=designs,
    )
    slew = jax.vmap(jnp.dot)(designs - particles.designs, designs - particles.designs)

    log_w_inc = risk_param * rewards - slew_rate * slew - entropy_mult * log_probs
    log_evidence_inc = jax.nn.logsumexp(history.log_weights + log_w_inc) - jax.nn.logsumexp(history.log_weights)
    next_log_weights, next_weights = normalize_log_weights(history.log_weights + log_w_inc)

    next_cache = Cache(
        observations=cache.observations.at[:, time_index].set(next_observations),
        designs=cache.designs.at[:, time_index - 1].set(designs),
    )

    rng_key, sub_key = random.split(rng_key)
    update_keys = random.split(sub_key, num_particles)

    next_belief, belief_info = dynamics.update_belief(
        rng_key=update_keys,
        alpha=alpha,
        belief=belief,
        observations=next_cache.observations,
        designs=next_cache.designs,
        time_index=time_index,
    )
    next_particles = Particles(
        carry=next_carry,
        observations=next_observations,
        designs=designs,
    )
    next_history = History(
        particles=next_particles,
        log_weights=next_log_weights,
        weights=next_weights,
        ancestors=ancestors,
        rewards=rewards,
    )
    return next_history, next_cache, next_belief, log_evidence_inc, history_info, belief_info


@partial(
    nnx.jit,
    static_argnames=(
        "num_time_steps",
        "num_particles",
        "reward_fn",
        "resample_fn",
        "stochastic",
    ),
)
def smc_for_bamdp(
    rng_key: Array,
    num_time_steps: int,
    num_particles: int,
    alpha: float,
    policy: RecurrentHistoryPolicy,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    slew_rate: float = 0.0,
    entropy_mult: float = 0.2,
    ess_threshold: float = 0.75,
    resample_fn: Callable = systematic_resampling,
    stochastic: bool = True,
) -> tuple[History, Belief, Array, HistoryInfo, BeliefInfo]:
    """Run the nested SMC forward sweep for BA-MDP trajectory sampling.

    Returns a scalar log-evidence estimate ``log Z_T`` in addition to the
    particle history. Under the identity
    ``J_alpha = (1 / risk_param) * log E_{p_phi}[prod Psi_t]``, dividing
    ``log_evidence`` by ``risk_param = (alpha - 1) / alpha`` yields the BAMDP
    objective. Evaluate a deterministic policy by passing ``stochastic=False``,
    ``ess_threshold=0.0`` (to disable outer resampling), and ``slew_rate=0.0``.

    Args:
        rng_key: Array
            Random key.
        num_time_steps: int
            Number of experimental steps T.
        num_particles: int
            Number of history particles N.
        alpha: float
            Robustness parameter in (0, 1).
        policy: RecurrentHistoryPolicy
            Recurrent design policy (frozen during the sweep).
        dynamics: BeliefDynamics
            Belief-conditioned transition object (``sample`` /
            ``init_belief`` / ``update_belief``).
        reward_fn: BAMDPReward
            ``reward_fn(alpha, next_obs, belief, obs, design) -> g_t^alpha``.
        slew_rate: float
            Penalty on design changes.
        entropy_mult: float
            Per-step entropy bonus weight. Adds ``-entropy_mult * log_prob``
            to the log-weight increment when ``stochastic=True``; ignored
            otherwise. Pass ``0.0`` for unbiased evaluation.
        ess_threshold: float
            ESS threshold for history resampling. ``0.0`` disables resampling.
        resample_fn: Callable
            Resampling function for history particles.
        stochastic: bool
            If True, sample designs from the policy; otherwise use the
            deterministic mean.

    Returns:
        tuple[History, SMCBelief, Array, HistoryInfo, BeliefInfo]
            Time-major history ``(T+1, N, ...)``; beliefs
            ``(T+1, N, ...)`` holding every step's decision-time belief
            with the final post-update belief appended; a scalar
            log-evidence estimate; and per-step outer/inner SMC
            diagnostics stacked along the leading time axis (T, ...).
    """
    design_dim = policy.dim

    rng_key, belief_subkey, init_subkey = random.split(rng_key, 3)
    belief_keys = random.split(belief_subkey, num_particles)
    init_belief = jax.vmap(dynamics.init_belief)(belief_keys)

    init_carry = policy.reset(num_particles)
    init_keys = random.split(init_subkey, num_particles)
    init_obs = jax.vmap(dynamics.likelihood.init)(init_keys)
    obs_dim = init_obs.shape[-1]
    init_designs = jnp.zeros((num_particles, policy.dim))

    init_particles = Particles(
        carry=init_carry,
        observations=init_obs,
        designs=init_designs,
    )
    init_history = History(
        particles=init_particles,
        log_weights=jnp.full((num_particles,), -jnp.log(num_particles)),
        weights=jnp.ones(num_particles) / num_particles,
        ancestors=jnp.arange(num_particles, dtype=jnp.int32),
        rewards=jnp.zeros(num_particles),
    )

    design_cache = jnp.zeros((num_particles, num_time_steps, design_dim))
    observation_cache = jnp.zeros((num_particles, num_time_steps + 1, obs_dim))
    observation_cache = observation_cache.at[:, 0].set(init_obs)
    init_cache = Cache(
        observations=observation_cache,
        designs=design_cache,
    )

    def smc_loop(carry, args):
        history, cache, belief = carry
        key, time_idx = args
        next_history, next_cache, next_belief, log_evidence_step, history_info, belief_info = smc_step(
            rng_key=key,
            history=history,
            belief=belief,
            cache=cache,
            alpha=alpha,
            policy=policy,
            dynamics=dynamics,
            reward_fn=reward_fn,
            slew_rate=slew_rate,
            entropy_mult=entropy_mult,
            ess_threshold=ess_threshold,
            resample_fn=resample_fn,
            stochastic=stochastic,
            time_index=time_idx,
        )
        return (
            (next_history, next_cache, next_belief),
            (next_history, belief, log_evidence_step, history_info, belief_info),
        )

    keys = random.split(rng_key, num_time_steps)
    time_indices = jnp.arange(1, num_time_steps + 1, dtype=jnp.int32)

    (_, _, last_belief), (
        all_history,
        all_beliefs,
        log_evidence_steps,
        history_info,
        belief_info,
    ) = jax.lax.scan(
        f=smc_loop,
        init=(init_history, init_cache, init_belief),
        xs=(keys, time_indices),
    )

    history = prepend_tree(init_history, all_history)
    beliefs = append_tree(all_beliefs, last_belief)
    log_evidence = jnp.sum(log_evidence_steps)
    return history, beliefs, log_evidence, history_info, belief_info


@partial(nnx.jit, static_argnames=("resample", "resample_fn"))
def backward_tracing(
    rng_key: Array,
    history: History,
    beliefs: SMCBelief,
    resample: bool = True,
    resample_fn: Callable = systematic_resampling,
) -> tuple[Particles, SMCBelief, Array]:
    """Genealogy tracking to recover smoothed trajectories and beliefs.

    Args:
        rng_key: Array
            Random key (used when resample=True).
        history: History
            Output of smc_for_bamdp (time-major), shape (T+1, N, ...).
        beliefs: SMCBelief
            Time-major beliefs from smc_for_bamdp, shape (T+1, N, ...).
        resample: bool
            If True, sample final particles proportional to weights.
        resample_fn: Callable
            Resampling function.

    Returns:
        tuple[Particles, SMCBelief, Array]
            traced_particles (T+1, N, ...), traced_beliefs (T, N, ...),
            and traced_indices (T+1, N) — the per-step ancestor index at
            which each surviving final particle was located. Useful for
            measuring genealogy depth via ``len(unique(traced_indices[t]))``.
    """
    _, num_particles = history.weights.shape

    ancestor = jax.lax.select(
        pred=resample,
        on_true=resample_fn(rng_key, history.weights[-1]),
        on_false=jnp.arange(num_particles, dtype=jnp.int32),
    )

    last_particles = tree_take(
        jax.tree.map(lambda x: x[-1], history.particles),
        ancestor,
    )

    def tracing_fn(idx, args):
        particles, ancestors = args
        a = ancestors[idx]
        return a, (a, tree_take(particles, a))

    _, (traced_indices_inner, traced_particles) = jax.lax.scan(
        f=tracing_fn,
        init=ancestor,
        xs=(
            jax.tree.map(lambda x: x[:-1], history.particles),
            history.ancestors[1:],
        ),
        reverse=True,
    )

    traced_particles = append_tree(traced_particles, last_particles)
    traced_beliefs = jax.vmap(tree_take, in_axes=(0, 0))(
        jax.tree.map(lambda x: x[:-1], beliefs),
        traced_indices_inner,
    )
    traced_indices = jnp.concatenate([traced_indices_inner, ancestor[None, :]], axis=0)

    return traced_particles, traced_beliefs, traced_indices


def score_climbing(
    rng_key: Array,
    num_time_steps: int,
    num_particles: int,
    alpha: float,
    policy: RecurrentHistoryPolicy,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    slew_rate: float,
    num_epochs: int,
    batch_size: int,
    entropy_mult: float = 0.0,
    learning_rate: float = 3e-4,
    grad_clip: float = 10.0,
    ess_threshold: float = 0.75,
    resample_fn: Callable = systematic_resampling,
    callback: Callable | None = None,
) -> RecurrentHistoryPolicy:
    r"""Score-climbing loop for the BA-MDP: alternate nested SMC (E) and policy gradient (M).

    The policy is mutated in place by the M-step updates; the same module is
    returned for convenience.

    Args:
        rng_key: Array
            Random key.
        num_time_steps: int
            Number of experimental steps T.
        num_particles: int
            Number of history particles N.
        alpha: float
            Sibson robustness parameter. Must not equal 1, where the
            Feynman-Kac potentials degenerate to uniform.
        policy: RecurrentHistoryPolicy
            Recurrent policy, updated in place.
        dynamics: BeliefDynamics
            Belief-conditioned transition object.
        reward_fn: BAMDPReward
            ``reward_fn(alpha, next_obs, belief, obs, design) -> g_t^alpha``.
        slew_rate: float
            Penalty on design changes $\|\xi_t - \xi_{t-1}\|^2$.
        num_epochs: int
            Number of E-M iterations.
        batch_size: int
            Mini-batch size for M-step gradient updates.
        entropy_mult: float
            Per-step entropy bonus weight passed to the E-step SMC sweep.
        learning_rate: float
            Adam learning rate used for the M-step.
        grad_clip: float
            Global L2 gradient-norm clip applied before the Adam update.
        ess_threshold: float
            ESS threshold for resampling.
        resample_fn: Callable
            Resampling function.
        callback: Callable | None
            Optional fn(epoch) called each epoch.

    Returns:
        RecurrentHistoryPolicy
            The updated policy module.
    """
    if alpha == 1.0:
        raise ValueError(
            "score_climbing is degenerate at alpha == 1: the Feynman-Kac "
            "potentials are uniform, so the twisted path measure carries no "
            "design signal and the M-step sign flips into minimising the "
            "policy's own log-likelihood; choose alpha != 1."
        )

    optimizer = nnx.Optimizer(
        policy,
        optax.chain(
            optax.clip_by_global_norm(grad_clip),
            optax.adam(learning_rate),
        ),
        wrt=nnx.Param,
    )
    sign = 1.0 if alpha > 1.0 else -1.0

    if callback is not None:
        callback(0, None)

    for epoch in range(num_epochs):

        rng_key, sub_key = random.split(rng_key)
        history, beliefs, _, history_info, belief_info = smc_for_bamdp(
            rng_key=sub_key,
            num_time_steps=num_time_steps,
            num_particles=num_particles,
            alpha=alpha,
            policy=policy,
            dynamics=dynamics,
            reward_fn=reward_fn,
            slew_rate=slew_rate,
            entropy_mult=entropy_mult,
            ess_threshold=ess_threshold,
            resample_fn=resample_fn,
            stochastic=True,
        )

        rng_key, sub_key = random.split(rng_key)
        traced_particles, traced_beliefs, traced_indices = backward_tracing(
            rng_key=sub_key,
            history=history,
            beliefs=beliefs,
            resample_fn=resample_fn,
        )

        losses: list[Array] = []
        grad_norms: list[Array] = []

        if isinstance(policy, BeliefGaussPolicy):
            flat_designs, flat_observations, flat_beliefs = flatten_belief_triples(
                traced_particles=traced_particles,
                traced_beliefs=traced_beliefs,
            )
            num_triples = flat_designs.shape[0]

            rng_key, sub_key = random.split(rng_key)
            batch_indices = batch_data(sub_key, num_triples, batch_size)
            for batch_idx in batch_indices:
                beliefs = jax.tree.map(lambda x: x[batch_idx, ...], flat_beliefs)
                designs = jax.tree.map(lambda x: x[batch_idx, ...], flat_designs)
                observations = jax.tree.map(lambda x: x[batch_idx, ...], flat_observations)
                loss, grad_norm = train_belief_gauss_policy(
                    policy=policy,
                    optimizer=optimizer,
                    designs=designs,
                    beliefs=beliefs,
                    observations=observations,
                    sign=sign,
                )
                losses.append(loss)
                grad_norms.append(grad_norm)
        elif isinstance(policy, PooledHistoryGaussPolicy):
            flat_obs, flat_designs, flat_time, flat_targets = flatten_pooled_triples(
                traced_particles=traced_particles,
            )
            num_triples = flat_targets.shape[0]
            flat_masks = (jnp.arange(flat_designs.shape[-2]) < (flat_time[..., None] - 1)).astype(flat_designs.dtype)

            rng_key, sub_key = random.split(rng_key)
            batch_indices = batch_data(sub_key, num_triples, batch_size)
            for batch_idx in batch_indices:
                loss, grad_norm = train_pooled_history_gauss_policy(
                    policy=policy,
                    optimizer=optimizer,
                    observations=flat_obs[batch_idx],
                    designs=flat_designs[batch_idx],
                    masks=flat_masks[batch_idx],
                    targets=flat_targets[batch_idx],
                    sign=sign,
                )
                losses.append(loss)
                grad_norms.append(grad_norm)
        else:
            rng_key, sub_key = random.split(rng_key)
            batch_indices = batch_data(sub_key, num_particles, batch_size)
            for batch_idx in batch_indices:
                designs = jax.tree.map(lambda x: x[:, batch_idx], traced_particles.designs)
                observations = jax.tree.map(lambda x: x[:, batch_idx], traced_particles.observations)
                loss, grad_norm = train_recurrent_history_gauss_policy(
                    policy=policy,
                    optimizer=optimizer,
                    observations=observations,
                    designs=designs,
                    sign=sign,
                )
                losses.append(loss)
                grad_norms.append(grad_norm)

        diagnostics = {
            "history_info": history_info,
            "belief_info": belief_info,
            "traced_indices": traced_indices,
            "losses": jnp.stack(losses) if losses else jnp.zeros((0,)),
            "grad_norms": jnp.stack(grad_norms) if grad_norms else jnp.zeros((0,)),
        }
        if callback is not None:
            callback(epoch + 1, diagnostics)

    return policy
