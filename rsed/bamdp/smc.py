"""
SMC-based trajectory sampling for the BA-MDP formulation of robust
sequential experimental design.
"""

from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp
from flax.training.train_state import TrainState
from jax import Array, random

from rsed.inference.utils import (
    effective_sample_size,
    normalize_log_weights,
    systematic_resampling,
)
from rsed.policies import train_gauss_belief_policy, train_gauss_recurrent_policy
from rsed.types import (
    Cache,
    History,
    Parameters,
    Particles,
    Policy,
    PRNGKey,
    SMCBelief,
)
from rsed.utils import append_tree, batch_data, prepend_tree, tree_take



def resample_history(
    rng_key: PRNGKey,
    history: History,
    resample_fn: Callable,
    ess_threshold: float = 0.75,
) -> History:
    """Adaptively resample history particles.

    Args:
        rng_key: PRNGKey
            Random key.
        history: History
            Current history particle cloud.
        resample_fn: Callable
            Resampling function.
        ess_threshold: float
            ESS threshold for history resampling.

    Returns:
        History
            Resampled history with ancestor indices recorded.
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
    cache: Cache,
    belief: SMCBelief,
    dynamics_fn: Callable,
    policy: Policy,
    policy_params: Parameters,
    update_belief: Callable,
    reward_fn: Callable,
    slew_rate: float,
    tempering: float,
    ess_threshold: float,
    resample_fn: Callable,
    time_index: int,
) -> tuple[History, Cache, SMCBelief]:
    """A single step of the BA-MDP SMC algorithm.

    Args:
        rng_key: PRNGKey
            Random key.
        history: History
            Current history particle cloud.
        cache: Cache
            Accumulated observation/design history buffers.
        belief: SMCBelief
            Per-history-particle beliefs.
        dynamics_fn: Callable
            (rng_key, belief, observation, design) -> next_observation.
        policy: Policy
            Design policy.
        policy_params: Parameters
            Frozen policy parameters.
        update_belief: Callable
            IBIS step (reweight, conditionally resample+move).
        reward_fn: Callable
            (next_observation, belief, observation, design) -> scalar.
        slew_rate: float
            Penalty on design changes.
        tempering: float
            Inverse temperature on the log potential.
        ess_threshold: float
            ESS threshold for history resampling.
        resample_fn: Callable
            Resampling function for history particles.
        time_index: int
            Current time step (1-indexed for the kernel).

    Returns:
        tuple[History, Cache, SMCBelief]
            Updated history, cache, and belief.
    """
    num_history_particles = history.log_weights.shape[0]

    # 1. Resample history particles
    rng_key, sub_key = random.split(rng_key)
    history = resample_history(
        rng_key=sub_key,
        history=history,
        resample_fn=resample_fn,
        ess_threshold=ess_threshold,
    )
    particles = history.particles
    ancestors = history.ancestors

    # 2. Resample beliefs and cache using the same ancestor indices
    belief = tree_take(belief, ancestors)
    cache = Cache(
        observations=cache.observations[:, ancestors],
        designs=cache.designs[:, ancestors],
    )

    # 3. Sample designs from policy
    rng_key, sub_key = random.split(rng_key)
    if policy.kind == "belief":
        _, designs, _ = policy.sample(
            rng_key=sub_key,
            params=policy_params,
            belief=belief,
            observation=particles.observations,
        )
        carry = particles.carry
    else:
        carry, designs, _ = policy.sample(
            rng_key=sub_key,
            params=policy_params,
            carry=particles.carry,
            observation=particles.observations,
            design=particles.designs,
        )

    # 4. Sample observations from predictive dynamics
    rng_key, sub_key = random.split(rng_key)
    pred_keys = random.split(sub_key, num_history_particles)
    next_observations = jax.vmap(dynamics_fn)(
        rng_key=pred_keys,
        belief=belief,
        observation=particles.observations,
        design=designs,
    )

    # 5. Compute reward and reweight
    rewards = jax.vmap(reward_fn)(
        next_observation=next_observations,
        belief=belief,
        observation=particles.observations,
        design=designs,
    )
    slew = jax.vmap(jnp.dot)(designs - particles.designs, designs - particles.designs)

    next_log_weights, next_weights = normalize_log_weights(
        history.log_weights + tempering * (rewards - slew_rate * slew),
    )

    # Record observations and designs into the cache
    next_cache = Cache(
        observations=cache.observations.at[time_index].set(next_observations),
        designs=cache.designs.at[time_index - 1].set(designs),
    )

    # 6. Update beliefs via IBIS step
    rng_key, sub_key = random.split(rng_key)
    update_keys = random.split(sub_key, num_history_particles)

    per_particle_obs = jnp.transpose(next_cache.observations, (1, 0, 2))
    per_particle_designs = jnp.transpose(next_cache.designs, (1, 0, 2))

    next_belief = jax.vmap(update_belief, in_axes=(0, 0, 0, 0, None))(
        update_keys,
        belief,
        per_particle_obs,
        per_particle_designs,
        time_index,
    )

    next_particles = Particles(
        carry=carry,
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
    return next_history, next_cache, next_belief



def smc_for_bamdp(
    rng_key: PRNGKey,
    horizon: int,
    num_history_particles: int,
    num_belief_particles: int,
    init_obs: Array,
    init_belief: Callable,
    dynamics_fn: Callable,
    policy: Policy,
    policy_params: Parameters,
    update_belief: Callable,
    reward_fn: Callable,
    slew_rate: float = 0.0,
    tempering: float = 0.1,
    ess_threshold: float = 0.75,
    resample_fn: Callable = systematic_resampling,
) -> History:
    """Run the nested SMC forward sweep for BA-MDP trajectory sampling.

    Args:
        rng_key: PRNGKey
            Random key.
        horizon: int
            Number of experimental steps T.
        num_history_particles: int
            Number of history particles N.
        num_belief_particles: int
            Number of belief particles M.
        init_obs: Array
            Initial observation $x_0$.
        dynamics_fn: Callable
            (rng_key, belief, observation, design) -> next_observation.
        policy: Policy
            Design policy.
        policy_params: Parameters
            Frozen policy parameters.
        init_belief: Callable
            (rng_key, num_particles) -> SMCBelief.
        update_belief: Callable
            IBIS step (reweight, conditionally resample+move).
        reward_fn: Callable
            (next_observation, belief, observation, design) -> scalar.
        slew_rate: float
            Penalty on design changes.
        tempering: float
            Inverse temperature on the log potential.
        ess_threshold: float
            ESS threshold for history resampling.
        resample_fn: Callable
            Resampling function for history particles.

    Returns:
        tuple[History, SMCBelief]
            Time-major history (T+1, N, ...) and decision-time beliefs
            (T, N, ...) at each step before the IBIS update.
    """
    # initialise beliefs: (N, M, theta_dim) etc.
    rng_key, sub_key = random.split(rng_key)
    belief_keys = random.split(sub_key, num_history_particles)
    init_belief = jax.vmap(init_belief, in_axes=(0, None))(belief_keys, num_belief_particles)

    # initialise history particles
    design_dim = policy.dim
    obs_dim = init_obs.shape[-1]

    init_carry = policy.reset(num_history_particles)
    init_obs = jnp.broadcast_to(init_obs, (num_history_particles, *init_obs.shape))
    init_designs = jnp.zeros((num_history_particles, policy.dim))

    init_particles = Particles(
        carry=init_carry,
        observations=init_obs,
        designs=init_designs,
    )
    init_history = History(
        particles=init_particles,
        log_weights=jnp.zeros(num_history_particles),
        weights=jnp.ones(num_history_particles) / num_history_particles,
        ancestors=jnp.arange(num_history_particles, dtype=jnp.int32),
        rewards=jnp.zeros(num_history_particles),
    )

    design_cache = jnp.zeros((horizon, num_history_particles, design_dim))
    observation_cache = jnp.zeros((horizon + 1, num_history_particles, obs_dim))
    observation_cache = observation_cache.at[0].set(init_obs)
    init_cache = Cache(
        observations=observation_cache,
        designs=design_cache,
    )

    def smc_loop(carry, args):
        history, cache, belief = carry
        key, time_idx = args
        next_history, next_cache, next_belief = smc_step(
            rng_key=key,
            history=history,
            cache=cache,
            belief=belief,
            dynamics_fn=dynamics_fn,
            policy=policy,
            policy_params=policy_params,
            update_belief=update_belief,
            reward_fn=reward_fn,
            slew_rate=slew_rate,
            tempering=tempering,
            ess_threshold=ess_threshold,
            resample_fn=resample_fn,
            time_index=time_idx,
        )
        return (next_history, next_cache, next_belief), (next_history, belief)

    keys = random.split(rng_key, horizon)
    time_indices = jnp.arange(1, horizon + 1, dtype=jnp.int32)

    (_, _, _), (all_history, all_beliefs) = jax.lax.scan(
        f=smc_loop,
        init=(init_history, init_cache, init_belief),
        xs=(keys, time_indices),
    )

    history = prepend_tree(init_history, all_history)
    return history, all_beliefs



def backward_tracing(
    rng_key: PRNGKey,
    history: History,
    beliefs: SMCBelief,
    resample: bool = True,
    resample_fn: Callable = systematic_resampling,
) -> tuple[Particles, SMCBelief]:
    """Genealogy tracking to recover smoothed trajectories and beliefs.

    Args:
        rng_key: PRNGKey
            Random key (used when resample=True).
        history: History
            Output of smc_for_bamdp (time-major), shape (T+1, N, ...).
        beliefs: SMCBelief
            Decision-time beliefs from smc_for_bamdp, shape (T, N, ...).
        resample: bool
            If True, sample final particles proportional to weights.
        resample_fn: Callable
            Resampling function.

    Returns:
        tuple[Particles, SMCBelief]
            traced_particles (T+1, N, ...) and traced_beliefs (T, N, ...).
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
    last_beliefs = tree_take(beliefs[-1], ancestor)

    def tracing_fn(idx, args):
        particles, bels, ancestors = args
        a = ancestors[idx]
        return a, (tree_take(particles, a), tree_take(bels, a))

    _, (traced_particles, traced_beliefs) = jax.lax.scan(
        f=tracing_fn,
        init=ancestor,
        xs=(
            jax.tree.map(lambda x: x[:-1], history.particles),
            beliefs,
            history.ancestors[1:],
        ),
        reverse=True,
    )
    traced_particles = append_tree(traced_particles, last_particles)
    traced_beliefs = append_tree(traced_beliefs, last_beliefs)
    return traced_particles, traced_beliefs


def score_climbing(
    rng_key: PRNGKey,
    horizon: int,
    num_history_particles: int,
    num_belief_particles: int,
    init_obs: Array,
    dynamics_fn: Callable,
    policy: Policy,
    learner: TrainState,
    num_epochs: int,
    batch_size: int,
    init_belief: Callable,
    update_belief: Callable,
    reward_fn: Callable,
    slew_rate: float = 0.0,
    tempering: float = 0.1,
    ess_threshold: float = 0.75,
    resample_fn: Callable = systematic_resampling,
    callback: Callable | None = None,
) -> TrainState:
    r"""Score-climbing loop for the BA-MDP: alternate nested SMC (E) and policy gradient (M).

    Args:
        rng_key: PRNGKey
            Random key.
        horizon: int
            Number of experimental steps T.
        num_history_particles: int
            Number of history particles N.
        num_belief_particles: int
            Number of belief particles M.
        init_obs: Array
            Initial observation $x_0$.
        dynamics_fn: Callable
            (rng_key, belief, observation, design) -> next_observation.
        policy: Policy
            Design policy.
        learner: TrainState
            Flax train state wrapping policy params and optimiser.
        num_epochs: int
            Number of E-M iterations.
        batch_size: int
            Mini-batch size for M-step gradient updates.
        init_belief: Callable
            (rng_key, num_particles) -> SMCBelief.
        update_belief: Callable
            IBIS step (reweight, conditionally resample+move).
        reward_fn: Callable
            (next_observation, belief, observation, design) -> scalar.
        slew_rate: float
            Penalty on design changes $\|\xi_t - \xi_{t-1}\|^2$.
        tempering: float
            Inverse temperature on the log potential.
        ess_threshold: float
            ESS threshold for resampling.
        resample_fn: Callable
            Resampling function.
        callback: Callable | None
            Optional fn(epoch, avg_reward) called each epoch.

    Returns:
        TrainState
            Updated train state.
    """

    for epoch in range(num_epochs):

        # --- E-step: nested SMC forward sweep ---
        rng_key, sub_key = random.split(rng_key, 2)
        history, beliefs = smc_for_bamdp(
            rng_key=sub_key,
            horizon=horizon,
            num_history_particles=num_history_particles,
            num_belief_particles=num_belief_particles,
            init_obs=init_obs,
            dynamics_fn=dynamics_fn,
            policy=policy,
            policy_params=learner.params,
            init_belief=init_belief,
            update_belief=update_belief,
            reward_fn=reward_fn,
            slew_rate=slew_rate,
            tempering=tempering,
            ess_threshold=ess_threshold,
            resample_fn=resample_fn,
        )

        avg_reward = jnp.mean(jnp.sum(history.rewards, axis=0))

        rng_key, sub_key = random.split(rng_key)
        traced_particles, traced_beliefs = backward_tracing(
            rng_key=sub_key, history=history, beliefs=beliefs, resample_fn=resample_fn,
        )

        # --- M-step: maximise policy log-prob on sampled trajectories ---
        total_loss = 0.0

        rng_key, sub_key = random.split(rng_key)
        batch_indices = batch_data(sub_key, num_history_particles, batch_size)
        for batch_idx in batch_indices:
            designs = jax.tree.map(lambda x: x[:, batch_idx], traced_particles.designs)
            observations = jax.tree.map(lambda x: x[:, batch_idx], traced_particles.observations)

            if policy.kind == "belief":
                batch_beliefs = jax.tree.map(lambda x: x[:, batch_idx], traced_beliefs)
                learner, batch_loss = train_gauss_belief_policy(
                    learner=learner,
                    policy=policy,
                    designs=designs[1:],
                    beliefs=batch_beliefs,
                    observations=observations[:-1],
                )
            else:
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
