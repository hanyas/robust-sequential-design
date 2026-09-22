"""SMC-based trajectory sampling for the BA-MDP formulation of robust sequential experimental design."""

from __future__ import annotations

from functools import partial
from typing import Callable

import jax
import jax.numpy as jnp
from flax import nnx
from jax import Array
from jax import random

from robayesed.inference.tilting import nominal_log_weights_from_alpha
from robayesed.inference.weights import effective_sample_size
from robayesed.inference.weights import normalize_log_weights
from robayesed.inference.weights import systematic_resampling
from robayesed.policy.belief import GaussSetPolicy
from robayesed.policy.pooling import GaussPoolingPolicy
from robayesed.policy.types import RecurrentPolicy
from robayesed.types import BAMDPReward
from robayesed.types import BeliefDynamics
from robayesed.types import BeliefInfo
from robayesed.types import BeliefT
from robayesed.types import Cache
from robayesed.types import History
from robayesed.types import HistoryInfo
from robayesed.types import Particles
from robayesed.types import SMCBelief
from robayesed.utils import append_tree
from robayesed.utils import prepend_tree
from robayesed.utils import tree_take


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
    belief: BeliefT,
    cache: Cache,
    alpha: float,
    policy: RecurrentPolicy | GaussPoolingPolicy | GaussSetPolicy,
    dynamics: BeliefDynamics[BeliefT],
    reward_fn: BAMDPReward[BeliefT],
    slew_rate: float,
    entropy_mult: float,
    ess_threshold: float,
    resample_fn: Callable,
    stochastic: bool,
    time_index: int,
) -> tuple[History, Cache, BeliefT, Array, HistoryInfo, BeliefInfo]:
    """A single BA-MDP SMC step.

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
            Robustness parameter in (0, 1). The per-step log-potential is
            ``risk_param * (g_t^alpha - slew_rate * slew)`` with
            ``risk_param = (alpha - 1) / alpha``.
        policy: GaussRecurrentPolicy | GaussPoolingPolicy | GaussSetPolicy
            Recurrent design policy.
        dynamics: BeliefDynamics
            Belief-conditioned transition; ``dynamics.sample`` advances the
            state and ``dynamics.update_belief`` performs the IBIS step.
        reward_fn: BAMDPReward
            ``reward_fn(alpha, next_obs, belief, obs, design) -> g_t^alpha``.
        slew_rate: float
            Penalty on design changes inside the risk-sensitive utility.
        entropy_mult: float
            Per-step entropy coefficient, in the same utility units as RSAC. Adds
            ``-risk_param * entropy_mult * log_prob`` to log weights when
            ``stochastic=True``; ignored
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
    if isinstance(policy, GaussSetPolicy):
        if not isinstance(belief, SMCBelief):
            raise TypeError("GaussSetPolicy requires particle-based beliefs")
        nominal_weights = None
        # Belief tokenizers use a second weight channel for the nominal posterior.
        if policy.encoder.tokenizer.num_weights > 1:
            _, nominal_weights = nominal_log_weights_from_alpha(
                belief, alpha, objective=getattr(dynamics, "objective", "sibson")
            )
        next_carry, design_sample, log_probs, design_mean = policy.sample_and_log_prob(
            rng_key=sub_key,
            belief=belief,
            observation=particles.observations,
            nominal_weights=nominal_weights,
        )
    elif isinstance(policy, GaussPoolingPolicy):
        mask = (jnp.arange(cache.designs.shape[-2]) < (time_index - 1)).astype(cache.designs.dtype)
        next_carry, design_sample, log_probs, design_mean = policy.sample_and_log_prob(
            rng_key=sub_key,
            observations=cache.observations,
            designs=cache.designs,
            mask=mask,
        )
    else:
        if particles.carry is None:
            raise TypeError("recurrent policy particles must carry recurrent state")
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

    rewards = reward_fn(alpha, next_observations, belief, particles.observations, designs)
    log_w_inc = risk_param * (
        rewards - slew_rate * jnp.sum(jnp.square(designs - particles.designs), axis=-1) - entropy_mult * log_probs
    )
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
    policy: RecurrentPolicy | GaussPoolingPolicy | GaussSetPolicy,
    dynamics: BeliefDynamics[BeliefT],
    reward_fn: BAMDPReward[BeliefT],
    *,
    alpha: float,
    slew_rate: float = 0.0,
    entropy_mult: float = 0.2,
    num_time_steps: int,
    num_particles: int,
    ess_threshold: float = 0.75,
    resample_fn: Callable = systematic_resampling,
    stochastic: bool = True,
) -> tuple[History, BeliefT, Array, HistoryInfo, BeliefInfo]:
    """Run the nested SMC forward sweep for BA-MDP trajectory sampling.

    Args:
        rng_key: Array
            Random key.
        policy: GaussRecurrentPolicy | GaussPoolingPolicy | GaussSetPolicy
            Recurrent design policy (frozen during the sweep).
        dynamics: BeliefDynamics
            Belief-conditioned transition object (``sample`` /
            ``init_belief`` / ``update_belief``).
        reward_fn: BAMDPReward
            ``reward_fn(alpha, next_obs, belief, obs, design) -> g_t^alpha``.
        alpha: float
            Robustness parameter in (0, 1).
        slew_rate: float
            Penalty on design changes inside the risk-sensitive utility.
        entropy_mult: float
            Per-step entropy coefficient, in the same utility units as RSAC. Adds
            ``-risk_param * entropy_mult * log_prob`` to log weights when
            ``stochastic=True``; ignored
            otherwise. Pass ``0.0`` for unbiased evaluation.
        num_time_steps: int
            Number of experimental steps T.
        num_particles: int
            Number of history particles N.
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
    init_belief = jax.vmap(lambda key: dynamics.init_belief(key, alpha=alpha))(belief_keys)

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
    beliefs: BeliefT,
    resample: bool = True,
    resample_fn: Callable = systematic_resampling,
) -> tuple[Particles, BeliefT, Array]:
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
