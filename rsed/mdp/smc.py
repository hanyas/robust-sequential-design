"""
SMC-based trajectory sampling for MDP control.
"""

from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp
from flax.training.train_state import TrainState
from jax import Array, random

from rsed.inference.utils import effective_sample_size, normalize_log_weights, systematic_resampling
from rsed.policies import train_gauss_recurrent_policy
from rsed.types import History, Parameters, Particles, Policy, PRNGKey
from rsed.utils import append_tree, batch_data, prepend_tree, tree_take


def resample_history(
    rng_key: PRNGKey,
    history: History,
    resample_fn: Callable,
    ess_threshold: float = 0.75,
) -> History:
    """Adaptively resample a History when ESS drops below threshold.

    Args:
        rng_key: PRNGKey
            Random key.
        history: History
            Current particle cloud.
        resample_fn: Callable
            Resampling function.
        ess_threshold: float
            ESS fraction to trigger resampling.

    Returns:
        History
            Updated history with ancestors set.
    """
    num_particles = history.log_weights.shape[0]
    ess = effective_sample_size(history.log_weights)
    should_resample = ess < ess_threshold * num_particles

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


def smc_step(
    rng_key: PRNGKey,
    history: History,
    dynamics_fn: Callable,
    policy: Policy,
    policy_params: Parameters,
    reward_fn: Callable,
    tempering: float,
    ess_threshold: float,
    resample_fn: Callable,
) -> tuple[History, History]:
    """A single SMC step.

    Args:
        rng_key: PRNGKey
            Random key.
        history: History
            Current particle cloud.
        dynamics_fn: Callable
            (rng_key, state, action) -> next_state.
        policy: Policy
            Recurrent policy.
        policy_params: Parameters
            Frozen policy parameters.
        reward_fn: Callable
            (state, action) -> scalar reward.
        tempering: float
            Inverse temperature eta.
        ess_threshold: float
            ESS fraction to trigger resampling.
        resample_fn: Callable
            Resampling function.

    Returns:
        History
            Updated history for the next step.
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


def smc_for_mdp(
    rng_key: PRNGKey,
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
        rng_key: PRNGKey
            Random key.
        horizon: int
            Number of time steps T.
        num_particles: int
            Number of trajectory particles N.
        init_obs: Array
            Initial observation, shape (state_dim,).
        dynamics_fn: Callable
            (rng_key, state, action) -> next_state.
        policy: Policy
            Recurrent policy.
        policy_params: Parameters
            Frozen policy parameters.
        reward_fn: Callable
            (state, action) -> scalar reward.
        tempering: float
            Inverse temperature on reward (eta).
        ess_threshold: float
            ESS fraction below which we resample.
        resample_fn: Callable
            Resampling strategy.

    Returns:
        History
            Time-major history with observations (T+1, N, state_dim),
            designs (T, N, action_dim), and weights/ancestors/rewards.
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


def backward_tracing(
    rng_key: PRNGKey,
    history: History,
    resample: bool = True,
    resample_fn: Callable = systematic_resampling,
) -> Particles:
    """Genealogy tracking to recover smoothed trajectories.

    Args:
        rng_key: PRNGKey
            Random key (used when resample=True).
        history: History
            Output of smc_for_mdp (time-major).
        resample: bool
            If True, sample final particles proportional to weights.
        resample_fn: Callable
            Resampling function.

    Returns:
        Particles
            Coherent traced trajectories (time-major).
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
    return append_tree(traced_particles, last_particles)


def score_climbing(
    rng_key: PRNGKey,
    num_epochs: int,
    horizon: int,
    num_particles: int,
    batch_size: int,
    init_obs: Array,
    dynamics_fn: Callable,
    reward_fn: Callable,
    policy: Policy,
    learner: TrainState,
    tempering: float = 0.1,
    ess_threshold: float = 0.75,
    resample_fn: Callable = systematic_resampling,
    callback: Callable | None = None,
) -> TrainState:
    """Score-climbing loop: alternate SMC (E) and policy gradient (M).

    Args:
        rng_key: PRNGKey
            Random key.
        num_epochs: int
            Number of E-M iterations.
        horizon: int
            MDP horizon T.
        num_particles: int
            SMC particle count N.
        batch_size: int
            Mini-batch size for M-step gradient updates.
        init_obs: Array
            Initial observation, shape (obs_dim,).
        dynamics_fn: Callable
            (rng_key, obs, design) -> next_obs.
        reward_fn: Callable
            (obs, design) -> scalar.
        policy: Policy
            Recurrent policy.
        learner: TrainState
            Flax TrainState wrapping policy params and optimiser.
        tempering: float
            Inverse temperature eta.
        ess_threshold: float
            Adaptive resampling threshold.
        resample_fn: Callable
            Resampling strategy.
        callback: Callable | None
            Optional fn(epoch, avg_reward) called each epoch.

    Returns:
        TrainState
            Updated train state.
    """

    for epoch in range(num_epochs):

        # --- E-step: SMC forward sweep ---
        rng_key, sub_key = random.split(rng_key, 2)
        history = smc_for_mdp(
            rng_key=sub_key,
            horizon=horizon,
            num_particles=num_particles,
            init_obs=init_obs,
            dynamics_fn=dynamics_fn,
            policy=policy,
            policy_params=learner.params,
            reward_fn=reward_fn,
            tempering=tempering,
            ess_threshold=ess_threshold,
            resample_fn=resample_fn,
        )

        avg_reward = jnp.mean(jnp.sum(history.rewards, axis=0))

        rng_key, sub_key = random.split(rng_key)
        particles = backward_tracing(rng_key=sub_key, history=history, resample_fn=resample_fn)

        # --- M-step: maximise policy log-prob on sampled data ---
        total_loss = 0.0

        rng_key, sub_key = random.split(rng_key)
        batch_indices = batch_data(sub_key, num_particles, batch_size)
        for batch_idx in batch_indices:
            designs = jax.tree.map(lambda x: x[:, batch_idx], particles.designs)
            observations = jax.tree.map(lambda x: x[:, batch_idx], particles.observations)

            learner, batch_loss = train_gauss_recurrent_policy(
                learner=learner,
                policy=policy,
                observations=observations,
                designs=designs,
            )
            total_loss += batch_loss

        if callback is not None:
            callback(epoch, avg_reward)

    return learner
