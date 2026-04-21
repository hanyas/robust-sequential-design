"""
SMC-based trajectory sampling for the BA-MDP formulation of robust
sequential experimental design.
"""

from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp
import optax
from flax import nnx
from jax import Array, random

from rsed.inference.utils import effective_sample_size, normalize_log_weights, systematic_resampling
from rsed.policy import train_gauss_belief_policy, train_gauss_recurrent_policy
from rsed.types import BeliefPolicy, Cache, History, Particles, PRNGKey, RecurrentPolicy, SMCBelief
from rsed.utils import append_tree, batch_data, prepend_tree, tree_take


def resample_history(
    rng_key: PRNGKey,
    history: History,
    resample_fn: Callable,
    ess_threshold: float = 0.75,
) -> History:
    """Adaptively resample history particles when ESS drops below threshold.

    Args:
        rng_key: PRNGKey
            Random key.
        history: History
            Current history particle cloud.
        resample_fn: Callable
            Resampling function.
        ess_threshold: float
            ESS fraction to trigger resampling.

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
    policy: RecurrentPolicy | BeliefPolicy,
    belief_update: Callable,
    reward_fn: Callable,
    slew_rate: float,
    temperature: float,
    ess_threshold: float,
    resample_fn: Callable,
    time_index: int,
) -> tuple[History, Cache, SMCBelief]:
    """A single BA-MDP SMC step.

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
        policy: RecurrentPolicy
            Recurrent design policy.
        belief_update: Callable
            IBIS step (reweight, conditionally resample+move).
        reward_fn: Callable
            (next_observation, belief, observation, design) -> scalar.
        slew_rate: float
            Penalty on design changes.
        temperature: float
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

    rng_key, sub_key = random.split(rng_key)
    history = resample_history(
        rng_key=sub_key,
        history=history,
        resample_fn=resample_fn,
        ess_threshold=ess_threshold,
    )
    particles = history.particles
    ancestors = history.ancestors

    belief = tree_take(belief, ancestors)
    cache = Cache(
        observations=cache.observations[:, ancestors],
        designs=cache.designs[:, ancestors],
    )

    rng_key, sub_key = random.split(rng_key)
    if isinstance(policy, RecurrentPolicy):
        next_carry, designs, _ = policy.sample(
            rng_key=sub_key,
            carry=particles.carry,
            observation=particles.observations,
            design=particles.designs,
        )
    else:
        _, designs, _ = policy.sample(
            rng_key=sub_key,
            belief=belief,
            observation=particles.observations,
        )
        next_carry = particles.carry

    rng_key, sub_key = random.split(rng_key)
    pred_keys = random.split(sub_key, num_history_particles)
    next_observations = jax.vmap(dynamics_fn)(
        rng_key=pred_keys,
        belief=belief,
        obs=particles.observations,
        design=designs,
    )

    rewards = jax.vmap(reward_fn)(
        next_obs=next_observations,
        belief=belief,
        obs=particles.observations,
        design=designs,
    )
    slew = jax.vmap(jnp.dot)(designs - particles.designs, designs - particles.designs)

    next_log_weights, next_weights = normalize_log_weights(
        history.log_weights + temperature * (rewards - slew_rate * slew),
    )

    next_cache = Cache(
        observations=cache.observations.at[time_index].set(next_observations),
        designs=cache.designs.at[time_index - 1].set(designs),
    )

    rng_key, sub_key = random.split(rng_key)
    update_keys = random.split(sub_key, num_history_particles)

    per_particle_obs = jnp.transpose(next_cache.observations, (1, 0, 2))
    per_particle_designs = jnp.transpose(next_cache.designs, (1, 0, 2))

    next_belief = jax.vmap(belief_update, in_axes=(0, 0, 0, 0, None))(
        update_keys,
        belief,
        per_particle_obs,
        per_particle_designs,
        time_index,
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
    return next_history, next_cache, next_belief


def smc_for_bamdp(
    rng_key: PRNGKey,
    num_time_steps: int,
    num_history_particles: int,
    num_belief_particles: int,
    init_obs: Array,
    init_belief: Callable,
    dynamics_fn: Callable,
    policy: RecurrentPolicy,
    belief_update: Callable,
    reward_fn: Callable,
    slew_rate: float = 0.0,
    temperature: float = 0.1,
    ess_threshold: float = 0.75,
    resample_fn: Callable = systematic_resampling,
) -> tuple[History, SMCBelief]:
    """Run the nested SMC forward sweep for BA-MDP trajectory sampling.

    Args:
        rng_key: PRNGKey
            Random key.
        num_time_steps: int
            Number of experimental steps T.
        num_history_particles: int
            Number of history particles N.
        num_belief_particles: int
            Number of belief particles M.
        init_obs: Array
            Initial observation $x_0$.
        init_belief: Callable
            (rng_key, num_particles) -> SMCBelief.
        dynamics_fn: Callable
            (rng_key, belief, observation, design) -> next_observation.
        policy: RecurrentPolicy
            Recurrent design policy (frozen during the sweep).
        belief_update: Callable
            IBIS step (reweight, conditionally resample+move).
        reward_fn: Callable
            (next_observation, belief, observation, design) -> scalar.
        slew_rate: float
            Penalty on design changes.
        temperature: float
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
    rng_key, sub_key = random.split(rng_key)
    belief_keys = random.split(sub_key, num_history_particles)
    init_belief = jax.vmap(init_belief, in_axes=(0, None))(belief_keys, num_belief_particles)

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

    design_cache = jnp.zeros((num_time_steps, num_history_particles, design_dim))
    observation_cache = jnp.zeros((num_time_steps + 1, num_history_particles, obs_dim))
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
            belief_update=belief_update,
            reward_fn=reward_fn,
            slew_rate=slew_rate,
            temperature=temperature,
            ess_threshold=ess_threshold,
            resample_fn=resample_fn,
            time_index=time_idx,
        )
        return (next_history, next_cache, next_belief), (next_history, belief)

    keys = random.split(rng_key, num_time_steps)
    time_indices = jnp.arange(1, num_time_steps + 1, dtype=jnp.int32)

    (_, _, final_belief), (all_history, all_beliefs) = jax.lax.scan(
        f=smc_loop,
        init=(init_history, init_cache, init_belief),
        xs=(keys, time_indices),
    )

    history = prepend_tree(init_history, all_history)
    beliefs = append_tree(all_beliefs, final_belief)
    return history, beliefs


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
            Time-major beliefs from smc_for_bamdp, shape (T+1, N, ...).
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

    def tracing_fn(idx, args):
        particles, ancestors = args
        a = ancestors[idx]
        return a, (a, tree_take(particles, a))

    _, (traced_indices, traced_particles) = jax.lax.scan(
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
        traced_indices,
    )

    return traced_particles, traced_beliefs


def prepare_belief_data(
    traced_designs: Array,
    traced_observations: Array,
    traced_beliefs: SMCBelief,
) -> tuple[Array, SMCBelief, Array]:
    """Flatten decision-time (design, belief, observation) triples for batched training.

    Pairs design at step t with belief used at step t and observation
    $x_{t-1}$, for t=1..T. The leading (T, N, ...) axes are merged into a
    single (T*N, ...) axis.

    Args:
        traced_particles: Particles
            Traced particle trajectories with leaves of shape (T+1, N, ...).
        traced_beliefs: SMCBelief
            Traced beliefs with leaves of shape (T, N, ...).

    Returns:
        tuple[Array, SMCBelief, Array]
            (designs, beliefs, observations) with leading axis T*N.
    """
    designs = traced_designs[1:]
    designs = designs.reshape((-1, designs.shape[-1]))

    observations = traced_observations[:-1]
    observations = observations.reshape((-1, observations.shape[-1]))

    beliefs = jax.tree.map(
        lambda x: x.reshape((-1,) + x.shape[2:]),
        traced_beliefs,
    )
    return designs, beliefs, observations


def score_climbing(
    rng_key: PRNGKey,
    num_history_particles: int,
    num_belief_particles: int,
    init_obs: Array,
    init_belief: Callable,
    dynamics_fn: Callable,
    belief_update: Callable,
    reward_fn: Callable,
    policy: RecurrentPolicy | BeliefPolicy,
    num_time_steps: int,
    num_epochs: int,
    batch_size: int,
    learning_rate: float = 3e-4,
    slew_rate: float = 0.0,
    temperature: float = 0.1,
    ess_threshold: float = 0.75,
    resample_fn: Callable = systematic_resampling,
    callback: Callable | None = None,
) -> RecurrentPolicy | BeliefPolicy:
    r"""Score-climbing loop for the BA-MDP: alternate nested SMC (E) and policy gradient (M).

    The policy is mutated in place by the M-step updates; the same module is
    returned for convenience.

    Args:
        rng_key: PRNGKey
            Random key.
        num_epochs: int
            Number of E-M iterations.
        num_time_steps: int
            Number of experimental steps T.
        num_history_particles: int
            Number of history particles N.
        num_belief_particles: int
            Number of belief particles M.
        batch_size: int
            Mini-batch size for M-step gradient updates.
        init_obs: Array
            Initial observation $x_0$.
        init_belief: Callable
            (rng_key, num_particles) -> SMCBelief.
        dynamics_fn: Callable
            (rng_key, belief, observation, design) -> next_observation.
        belief_update: Callable
            IBIS step (reweight, conditionally resample+move).
        reward_fn: Callable
            (next_observation, belief, observation, design) -> scalar.
        policy: RecurrentPolicy
            Recurrent policy, updated in place.
        learning_rate: float
            Adam learning rate used for the M-step.
        slew_rate: float
            Penalty on design changes $\|\xi_t - \xi_{t-1}\|^2$.
        temperature: float
            Inverse temperature on the log potential.
        ess_threshold: float
            ESS threshold for resampling.
        resample_fn: Callable
            Resampling function.
        callback: Callable | None
            Optional fn(epoch, avg_reward) called each epoch.

    Returns:
        RecurrentPolicy
            The updated policy module.
    """
    optimizer = nnx.Optimizer(policy, optax.adam(learning_rate), wrt=nnx.Param)

    for epoch in range(num_epochs):

        rng_key, sub_key = random.split(rng_key)
        history, beliefs = smc_for_bamdp(
            rng_key=sub_key,
            num_time_steps=num_time_steps,
            num_history_particles=num_history_particles,
            num_belief_particles=num_belief_particles,
            init_obs=init_obs,
            init_belief=init_belief,
            dynamics_fn=dynamics_fn,
            policy=policy,
            belief_update=belief_update,
            reward_fn=reward_fn,
            slew_rate=slew_rate,
            temperature=temperature,
            ess_threshold=ess_threshold,
            resample_fn=resample_fn,
        )

        avg_reward = jnp.mean(jnp.sum(history.rewards, axis=0))

        rng_key, sub_key = random.split(rng_key)
        traced_particles, traced_beliefs = backward_tracing(
            rng_key=sub_key,
            history=history,
            beliefs=beliefs,
            resample_fn=resample_fn,
        )

        rng_key, sub_key = random.split(rng_key)
        if isinstance(policy, RecurrentPolicy):
            batch_indices = batch_data(sub_key, num_history_particles, batch_size)
            for batch_idx in batch_indices:
                designs = jax.tree.map(lambda x: x[:, batch_idx], traced_particles.designs)
                observations = jax.tree.map(lambda x: x[:, batch_idx], traced_particles.observations)
                train_gauss_recurrent_policy(
                    policy=policy,
                    optimizer=optimizer,
                    observations=observations,
                    designs=designs,
                )
        else:
            all_designs, all_beliefs, all_observations = prepare_belief_data(
                traced_designs=traced_particles.designs,
                traced_observations=traced_particles.observations,
                traced_beliefs=traced_beliefs,
            )
            data_size = all_designs.shape[0]
            batch_indices = batch_data(sub_key, data_size, batch_size)
            for batch_idx in batch_indices:
                train_gauss_belief_policy(
                    policy=policy,
                    optimizer=optimizer,
                    designs=all_designs[batch_idx],
                    beliefs=jax.tree.map(lambda x: x[batch_idx], all_beliefs),
                    observations=all_observations[batch_idx],
                )

        if callback is not None:
            callback(epoch, avg_reward)

    return policy
