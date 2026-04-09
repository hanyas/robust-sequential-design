"""
SMC-based trajectory sampling for MDP control.
"""

from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp
from jax import Array, random

from rsed.inference.utils import (
    effective_sample_size,
    normalize_log_weights,
    systematic_resampling,
)
from rsed.types import History, Parameters, Particles, Policy
from rsed.utils import append_tree, prepend_tree, tree_take

# ------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------


def resample_history(
    rng_key: Array,
    history: History,
    resample_fn: Callable,
    ess_threshold: float = 0.75,
) -> History:
    """Adaptively resample a History when ESS drops below threshold.

    Mirrors resample_smc_belief from rsed.inference.belief, adapted for
    History / Particles via tree_take.

    Args:
        rng_key:       PRNG key.
        history:       current particle cloud.
        resample_fn:   resampling function (e.g. systematic_resampling).
        ess_threshold: ESS fraction below which resampling is triggered.

    Returns:
        Updated History with ancestors set; if resampled,
        particles are shuffled and log_weights reset to uniform.
    """
    num_particles = history.log_weights.shape[0]
    should_resample = (
        effective_sample_size(history.log_weights) < ess_threshold * num_particles
    )

    def do_resample(current: History) -> History:
        indices = resample_fn(rng_key, current.weights)
        return current._replace(
            particles=tree_take(current.particles, indices),
            log_weights=jnp.zeros(num_particles),
            weights=jnp.ones(num_particles) / num_particles,
            ancestors=indices,
        )

    def no_resample(current: History) -> History:
        indices = jnp.arange(num_particles, dtype=jnp.int32)
        return current._replace(ancestors=indices)

    return jax.lax.cond(should_resample, do_resample, no_resample, history)


# ------------------------------------------------------------------
# SMC step
# ------------------------------------------------------------------


def smc_step(
    rng_key: Array,
    history: History,
    dynamics_fn: Callable,
    policy: Policy,
    policy_params: Parameters,
    reward_fn: Callable,
    tempering: float,
    ess_threshold: float,
    resample_fn: Callable,
) -> tuple[History, History]:
    """A single SMC step..

    Args:
        rng_key:       PRNG key.
        history:       current particle cloud.
        policy:        recurrent Policy.
        policy_params: frozen policy parameters.
        dynamics_fn:   (rng_key, state, action) -> next_state.
        reward_fn:     (state, action) -> scalar reward.
        tempering:     inverse temperature eta.
        ess_threshold: ESS fraction below which particles are resampled.
        resample_fn:   resampling function.

    Returns:
        next_state:  updated History (carry for the next step).
        step_output: History snapshot for trajectory accumulation,
                     with observations *before* the transition.
    """
    num_particles = history.log_weights.shape[0]

    rng_key, sub_key = random.split(rng_key, 2)
    history = resample_history(
        rng_key=sub_key,
        history=history,
        resample_fn=resample_fn,
        ess_threshold=ess_threshold,
    )
    particles = history.particles
    ancestors = history.ancestors

    # --- sample action from policy ---
    rng_key, sub_key = random.split(rng_key, 2)
    next_carry, designs, _ = policy.sample(
        rng_key=sub_key,
        params=policy_params,
        carry=particles.carry,
        observation=particles.observations,
        design=particles.designs,
    )

    # --- propagate dynamics ---
    dyn_keys = random.split(rng_key, num_particles)
    next_observations = jax.vmap(dynamics_fn)(
        rng_key=dyn_keys,
        observation=particles.observations,
        design=designs,
    )

    # --- reward and weight update ---
    rewards = jax.vmap(reward_fn)(particles.observations, designs)
    next_log_weights, next_weights = normalize_log_weights(
        history.log_weights + tempering * rewards,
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
    return next_history


# ------------------------------------------------------------------
# SMC sampler
# ------------------------------------------------------------------


def smc_for_mdp(
    rng_key: Array,
    horizon: int,
    num_particles: int,
    init_obs: Array,
    dynamics_fn: Callable,
    policy: Policy,
    policy_params: Parameters,
    reward_fn: Callable,
    tempering: float = 0.1,
    ess_threshold: float = 0.75,
    resample_fn: Callable = systematic_resampling,
) -> History:
    """Run an SMC forward sweep for MDP trajectory sampling.

    Args:
        rng_key:        PRNG key.
        horizon:        number of time steps T.
        num_particles:  number of trajectory particles N.
        init_obs:       (state_dim,) initial observation
        dynamics_fn:    (rng_key, state, action) -> next_state.
        reward_fn:      (state, action) -> scalar reward.
        policy:         recurrent Policy.
        policy_params:  frozen policy parameters.
        tempering:      inverse temperature on reward (eta).
        ess_threshold:  ESS fraction below which we resample.
        resample_fn:    resampling strategy (default systematic).

    Returns:
        History with time-major arrays:
          particles.observations: (T+1, N, state_dim)  — states at times 0..T
          particles.designs:      (T,   N, action_dim) — actions at times 0..T-1
          log_weights:            (T+1, N)
          weights:                (T+1, N)
          ancestors:     (T+1, N)
          rewards:                (T,   N)
    """

    init_carry = policy.reset(num_particles)
    init_obs = jnp.broadcast_to(init_obs, (num_particles, *init_obs.shape))
    init_designs = jnp.zeros((num_particles, policy.dim))

    init_particles = Particles(
        carry=init_carry,
        observations=init_obs,
        designs=init_designs,
    )
    init_history = History(
        particles=init_particles,
        log_weights=jnp.zeros(num_particles),
        weights=jnp.ones(num_particles) / num_particles,
        ancestors=jnp.arange(num_particles, dtype=jnp.int32),
        rewards=jnp.zeros(num_particles),
    )

    def smc_loop(current: History, key: Array):
        next_history = smc_step(
            rng_key=key,
            history=current,
            dynamics_fn=dynamics_fn,
            policy=policy,
            policy_params=policy_params,
            reward_fn=reward_fn,
            tempering=tempering,
            ess_threshold=ess_threshold,
            resample_fn=resample_fn,
        )
        return next_history, next_history

    keys = random.split(rng_key, horizon)
    _, all_history = jax.lax.scan(smc_loop, init_history, keys)

    return prepend_tree(init_history, all_history)


# ------------------------------------------------------------------
# backward tracing
# ------------------------------------------------------------------


def backward_tracing(
    rng_key: Array,
    history: History,
    resample: bool = True,
    resample_fn: Callable = systematic_resampling,
) -> Particles:
    """Genealogy tracking to recover smoothed trajectories.

    Args:
        rng_key:      PRNG key (used when resample=True).
        history:      output of smc_for_mdp (time-major).
        resample:     if True, sample final particles proportional to weights;
                      otherwise trace back all final particles.
        resample_fn:  resampling function.

    Returns:
        Particles with coherent traced trajectories (time-major).
    """
    _, num_particles = history.weights.shape

    # sample or identity at the final time step
    ancestor = jax.lax.select(
        pred=resample,
        on_true=resample_fn(rng_key, history.weights[-1]),
        on_false=jnp.arange(num_particles, dtype=jnp.int32),
    )

    last_particles = tree_take(
        jax.tree.map(lambda x: x[-1], history.particles),
        ancestor,
    )

    # trace genealogy backward through ancestor indices
    def tracing_fn(idx, args):
        particles, ancestors = args
        a = ancestors[idx]
        traced = tree_take(particles, a)
        return a, traced

    _, traced_particles = jax.lax.scan(
        f=tracing_fn,
        init=ancestor,
        xs=(
            jax.tree.map(lambda x: x[:-1], history.particles),
            history.ancestors[1:],
        ),
        reverse=True,
    )

    # append final particles
    return append_tree(traced_particles, last_particles)
