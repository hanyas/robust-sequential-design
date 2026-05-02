"""
SMC-based trajectory sampling for MDP control.
"""

from __future__ import annotations

from typing import Callable

from flax import nnx
import jax
from jax import Array
from jax import random
import jax.numpy as jnp
import optax

from rsed.types import History
from rsed.types import Particles
from rsed.inference.utils import effective_sample_size
from rsed.inference.utils import normalize_log_weights
from rsed.inference.utils import systematic_resampling
from rsed.policy import RecurrentHistoryGaussPolicy
from rsed.policy import train_recurrent_history_gauss_policy
from rsed.policy.utils import batch_data
from rsed.types import Dynamics
from rsed.types import MDPReward
from rsed.types import PRNGKey
from rsed.utils import append_tree
from rsed.utils import prepend_tree
from rsed.utils import tree_take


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

    return jax.lax.cond(should_resample, do_resample, no_resample, history)


def smc_step(
    rng_key: PRNGKey,
    history: History,
    policy: RecurrentHistoryGaussPolicy,
    dynamics: Dynamics,
    reward_fn: MDPReward,
    temperature: float,
    ess_threshold: float,
    resample_fn: Callable,
    stochastic: bool,
) -> History:
    """A single SMC step.

    Args:
        rng_key: PRNGKey
            Random key.
        history: History
            Current particle cloud.
        dynamics: Dynamics
            Sample-able transition.
        policy: RecurrentHistoryGaussPolicy
            Recurrent policy.
        reward_fn: MDPReward
            ``reward_fn(obs, design) -> reward``.
        temperature: float
            Inverse temperature.
        ess_threshold: float
            ESS fraction to trigger resampling.
        resample_fn: Callable
            Resampling function.
        stochastic: bool
            If True, sample designs from the policy; otherwise use the
            deterministic mean.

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

    # --- sample / mean action from policy ---
    rng_key, sub_key = random.split(rng_key, 2)
    next_carry, design_sample, design_mean = policy.sample(
        rng_key=sub_key,
        carry=particles.carry,
        observation=particles.observations,
        design=particles.designs,
    )
    designs = jax.lax.select(stochastic, design_sample, design_mean)

    # --- propagate dynamics ---
    dyn_keys = random.split(rng_key, num_particles)
    next_observations = dynamics.sample(rng_key=dyn_keys, observation=particles.observations, design=designs)

    # --- reward and weight update ---
    rewards = reward_fn(observation=particles.observations, design=designs)
    next_log_weights, next_weights = normalize_log_weights(
        history.log_weights + temperature * rewards,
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
    num_time_steps: int,
    num_particles: int,
    policy: RecurrentHistoryGaussPolicy,
    dynamics: Dynamics,
    reward_fn: MDPReward,
    temperature: float = 0.1,
    ess_threshold: float = 0.75,
    resample_fn: Callable = systematic_resampling,
    stochastic: bool = True,
) -> History:
    """Run an SMC forward sweep for MDP trajectory sampling.

    Args:
        rng_key: PRNGKey
            Random key.
        dynamics: Dynamics
            Sample-able transition.
        reward_fn: MDPReward
            ``reward_fn(obs, design) -> reward``.
        num_time_steps: int
            Number of time steps T.
        num_particles: int
            Number of trajectory particles N.
        policy: RecurrentHistoryGaussPolicy
            Recurrent policy (frozen during the sweep).
        temperature: float
            Inverse temperature on reward.
        ess_threshold: float
            ESS fraction below which we resample. Pass ``0.0`` to disable.
        resample_fn: Callable
            Resampling strategy.
        stochastic: bool
            If True, sample designs from the policy; otherwise use the
            deterministic mean. Use ``stochastic=False`` together with
            ``ess_threshold=0.0`` to evaluate a fixed policy without any
            SMC reweighting bias.

    Returns:
        History
            Time-major history with observations (T+1, N, state_dim),
            designs (T, N, action_dim), and weights/ancestors/rewards.
    """
    init_carry = policy.reset(num_particles)
    rng_key, init_subkey = random.split(rng_key)
    init_keys = random.split(init_subkey, num_particles)
    init_obs = jax.vmap(dynamics.likelihood.init)(init_keys)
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
            policy=policy,
            dynamics=dynamics,
            reward_fn=reward_fn,
            temperature=temperature,
            ess_threshold=ess_threshold,
            resample_fn=resample_fn,
            stochastic=stochastic,
        )
        return next_history, next_history

    keys = random.split(rng_key, num_time_steps)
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
    num_time_steps: int,
    num_particles: int,
    policy: RecurrentHistoryGaussPolicy,
    dynamics: Dynamics,
    reward_fn: MDPReward,
    temperature: float,
    num_epochs: int,
    batch_size: int,
    learning_rate: float = 3e-4,
    ess_threshold: float = 0.75,
    resample_fn: Callable = systematic_resampling,
    callback: Callable | None = None,
) -> RecurrentHistoryGaussPolicy:
    """Score-climbing loop: alternate SMC (E) and policy gradient (M).

    The policy is mutated in place by the M-step updates; the same module is
    returned for convenience.

    Args:
        rng_key: PRNGKey
            Random key.
        dynamics: Dynamics
            Sample-able transition.
        reward_fn: MDPReward
            ``reward_fn(obs, design) -> reward``.
        num_time_steps: int
            Trajectory length T.
        num_particles: int
            SMC particle count N.
        policy: RecurrentHistoryGaussPolicy
            Recurrent policy, updated in place.
        temperature: float
            Inverse temperature.
        num_epochs: int
            Number of E-M iterations.
        batch_size: int
            Mini-batch size for M-step gradient updates.
        learning_rate: float
            Adam learning rate used for the M-step.
        ess_threshold: float
            Adaptive resampling threshold.
        resample_fn: Callable
            Resampling strategy.
        callback: Callable | None
            Optional ``fn(epoch)`` called at the start of every epoch and
            once more after the final epoch.

    Returns:
        RecurrentHistoryGaussPolicy
            The updated policy module.
    """
    optimizer = nnx.Optimizer(policy, optax.adamw(learning_rate), wrt=nnx.Param)

    if callback is not None:
        callback(0)

    for epoch in range(num_epochs):
        # --- E-step: SMC forward sweep ---
        rng_key, sub_key = random.split(rng_key, 2)
        history = smc_for_mdp(
            rng_key=sub_key,
            num_time_steps=num_time_steps,
            num_particles=num_particles,
            policy=policy,
            dynamics=dynamics,
            reward_fn=reward_fn,
            temperature=temperature,
            ess_threshold=ess_threshold,
            resample_fn=resample_fn,
        )

        rng_key, sub_key = random.split(rng_key)
        particles = backward_tracing(rng_key=sub_key, history=history, resample_fn=resample_fn)

        # --- M-step: maximise policy log-prob on sampled data ---
        rng_key, sub_key = random.split(rng_key)
        batch_indices = batch_data(sub_key, num_particles, batch_size)
        for batch_idx in batch_indices:
            designs = jax.tree.map(lambda x: x[:, batch_idx], particles.designs)
            observations = jax.tree.map(lambda x: x[:, batch_idx], particles.observations)

            train_recurrent_history_gauss_policy(
                policy=policy,
                optimizer=optimizer,
                observations=observations,
                designs=designs,
            )

        if callback is not None:
            callback(epoch + 1)

    return policy
