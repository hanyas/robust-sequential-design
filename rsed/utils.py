from __future__ import annotations

import math
from functools import partial
from typing import Any, Callable, TypeVar

import jax
import jax.numpy as jnp
from jax import Array, random

from rsed.types import PRNGKey, SMCBelief

T = TypeVar("T")


@partial(jax.jit, static_argnames=("data_size", "batch_size", "skip_last"))
def batch_data(
    rng_key: PRNGKey,
    data_size: int,
    batch_size: int,
    skip_last: bool = True,
) -> list[Array]:
    """Shuffle data indices and split into batches.

    Args:
        rng_key: PRNGKey
            Random key for shuffling.
        data_size: int
            Total number of data points.
        batch_size: int
            Size of each batch.
        skip_last: bool
            Whether to drop the last incomplete batch.

    Returns:
        list[Array]
            List of index arrays, one per batch.
    """
    batch_idx = random.permutation(rng_key, data_size)

    if skip_last:
        num_batches = data_size // batch_size
        batch_idx = batch_idx[: num_batches * batch_size]
    else:
        num_batches = math.ceil(data_size / batch_size)

    return jnp.array_split(batch_idx, num_batches)


def custom_split(rng_key: PRNGKey, num: int) -> tuple[Array, Array]:
    """Split a key into a new key and an array of num subkeys.

    Args:
        rng_key: PRNGKey
            Key to split.
        num: int
            Number of subkeys to generate.

    Returns:
        tuple[Array, Array]
            Updated key and array of subkeys.
    """
    keys = random.split(rng_key, num + 1)
    return keys[0], keys[1:]


def tree_take(tree: Any, indices: Array) -> Any:
    """Index into every leaf of a pytree along its leading axis.

    Args:
        tree: Any
            Pytree whose leaves are arrays (or None).
        indices: Array
            Integer indices to select.

    Returns:
        Any
            Pytree with the same structure, leaves indexed by indices.
    """
    return jax.tree.map(
        lambda x: x if x is None else x[indices],
        tree,
        is_leaf=lambda x: x is None,
    )


def prepend_tree(initial: T, history: T) -> T:
    """Prepend a single element to every leaf of a time-major pytree.

    Args:
        initial: T
            Pytree representing the element at time 0.
        history: T
            Pytree with a leading time axis of length T.

    Returns:
        T
            Pytree with a leading time axis of length T+1.
    """
    return jax.tree.map(
        lambda init, hist: jnp.concatenate([init[None, ...], hist], axis=0),
        initial,
        history,
    )


def append_tree(history: T, final: T) -> T:
    """Append a single element to every leaf of a time-major pytree.

    Args:
        history: T
            Pytree with a leading time axis of length T.
        final: T
            Pytree representing the element at time T.

    Returns:
        T
            Pytree with a leading time axis of length T+1.
    """
    return jax.tree.map(
        lambda hist, fin: jnp.concatenate([hist, fin[None, ...]], axis=0),
        history,
        final,
    )


def info_gain_increment(
    belief: SMCBelief,
    log_likelihoods: Array,
) -> Array:
    r"""Compute the one-step information gain increment.

    Args:
        belief: SMCBelief
            Current belief, before incorporating the new log-likelihoods.
        log_likelihoods: Array
            Per-particle log-likelihoods
            $\log f(x_{t+1} \mid x_t, \xi_t, \theta^{(i)})$.

    Returns:
        Array
            Scalar information gain increment $g_t$.
    """
    # Updated (unnormalized) log-weights and normalized weights
    updated_log_weights = belief.log_weights + log_likelihoods
    updated_weights = jax.nn.softmax(updated_log_weights)

    # E_{q_t}[log f_t]
    posterior_expectation = jnp.dot(updated_weights, log_likelihoods)

    # log E_{q_{t-1}}[f_t]
    log_marginal = jax.nn.logsumexp(updated_log_weights) - jax.nn.logsumexp(belief.log_weights)

    return posterior_expectation - log_marginal


def robust_info_gain_increment(
    alpha: float,
    belief: SMCBelief,
    log_likelihoods: Array,
) -> tuple[Array, Array]:
    r"""Compute the one-step robust information increment and log-potential.

    Args:
        alpha: float
            Robustness parameter in (0, 1).
        belief: SMCBelief
            Current alpha-tilted SMC belief, before incorporating
            the new log-likelihoods.
        log_likelihoods: Array
            Per-particle log-likelihoods
            $\log f(x_{t+1} \mid x_t, \xi_t, \theta^{(i)})$.

    Returns:
        tuple[Array, Array]
            Log increment $g_t^\alpha$ and log potential $\log \Psi_t$.
    """
    from rsed.inference.utils import nominal_log_weights_from_alpha

    log_nom_weights, _ = nominal_log_weights_from_alpha(belief, alpha)
    log_E_alpha_f_alpha = jax.nn.logsumexp(belief.log_weights + alpha * log_likelihoods)
    log_E_nom_f = jax.nn.logsumexp(log_nom_weights + log_likelihoods)

    log_increment = (log_E_alpha_f_alpha - alpha * log_E_nom_f) / (alpha - 1.0)
    log_potential = log_E_alpha_f_alpha / alpha - log_E_nom_f

    return log_increment, log_potential


def policy_evaluation_for_mdp(
    rng_key: PRNGKey,
    policy: Any,
    init_obs: Array,
    dynamics_fn: Callable,
    reward_fn: Callable,
    num_time_steps: int,
    num_rollouts: int,
    stochastic: bool = False,
) -> tuple[Array, Array, Array]:
    """Roll out ``num_rollouts`` parallel trajectories under a recurrent policy.

    The rollouts are batched directly: the initial carry, design, and
    observation are broadcast along a leading axis and the scan advances all
    trajectories in lockstep. ``dynamics_fn`` and ``reward_fn`` are expected
    to broadcast over that axis.

    Args:
        rng_key: PRNGKey
            Random key.
        policy: Any
            Recurrent policy exposing
            ``mean(carry, observation, design) -> (next_carry, design)`` and
            ``sample(rng_key, carry, observation, design) -> (next_carry, design, _)``.
        init_obs: Array
            Initial observation, shape ``(obs_dim,)``.
        dynamics_fn: Callable
            ``(rng_keys, observations, designs) -> next_observations``, batched
            over the leading axis.
        reward_fn: Callable
            ``(observations, designs) -> rewards``, batched over the leading axis.
        num_time_steps: int
            Trajectory length T.
        num_rollouts: int
            Number of parallel trajectories.
        stochastic: bool
            If True, sample designs from the policy; otherwise use its mean.

    Returns:
        tuple[Array, Array, Array]
            (returns, observations, designs) with shapes
            ``(num_rollouts,)``, ``(num_rollouts, T+1, obs_dim)``,
            ``(num_rollouts, T, design_dim)``.
    """
    init_carry = policy.reset(num_rollouts)
    init_design = jnp.zeros((num_rollouts, policy.dim))
    init_obs_batch = jnp.broadcast_to(init_obs, (num_rollouts, *init_obs.shape))

    def step(carry, step_key):
        obs, policy_carry, prev_design = carry

        policy_key, dyn_key = random.split(step_key)
        next_carry, design_sample, design_mean = policy.sample(policy_key, policy_carry, obs, prev_design)
        design = jax.lax.select(stochastic, design_sample, design_mean)

        reward = reward_fn(obs, design)
        dyn_keys = random.split(dyn_key, num_rollouts)
        next_obs = dynamics_fn(dyn_keys, obs, design)
        return (next_obs, next_carry, design), (obs, design, reward)

    step_keys = random.split(rng_key, num_time_steps)
    (last_obs, _, _), (all_obs, all_designs, all_rewards) = jax.lax.scan(
        f=step,
        init=(init_obs_batch, init_carry, init_design),
        xs=step_keys,
    )

    returns = jnp.sum(all_rewards, axis=0)
    observations = jnp.swapaxes(append_tree(all_obs, last_obs), 0, 1)
    designs = jnp.swapaxes(all_designs, 0, 1)
    return returns, observations, designs


def policy_evaluation_for_bamdp(
    rng_key: PRNGKey,
    policy: Any,
    init_obs: Array,
    dynamics_fn: Callable,
    reward_fn: Callable,
    init_belief: Callable,
    belief_update: Callable,
    num_time_steps: int,
    num_rollouts: int,
    num_belief_particles: int,
    stochastic: bool = False,
) -> tuple[Array, Array, Array]:
    """Roll out ``num_rollouts`` parallel trajectories under a POMDP policy.

    Dispatches on the policy type: a ``RecurrentGaussPolicy`` is rolled out
    by carrying its GRU state, while a ``BeliefGaussPolicy`` is rolled out
    by conditioning on the per-rollout SMC belief. In both cases an SMC
    belief is tracked per rollout via ``init_belief`` and ``belief_update``
    so that the BA-MDP ``reward_fn`` (which depends on the belief) can be
    evaluated along the trajectory. ``dynamics_fn`` is evaluated on the true
    system and must broadcast over the leading rollout axis.

    Args:
        rng_key: PRNGKey
            Random key.
        policy: Any
            Either a ``RecurrentGaussPolicy`` or a ``BeliefGaussPolicy``.
        init_obs: Array
            Initial observation, shape ``(obs_dim,)``.
        dynamics_fn: Callable
            ``(rng_keys, observations, designs) -> next_observations``, batched
            over the leading rollout axis.
        reward_fn: Callable
            ``(next_obs, belief, obs, design) -> reward``, evaluated on a
            single rollout; batched internally via ``vmap``.
        init_belief: Callable
            ``(rng_key, num_particles) -> SMCBelief``.
        belief_update: Callable
            ``(rng_key, belief, observations, designs, time_index) -> belief``.
        num_time_steps: int
            Trajectory length T.
        num_rollouts: int
            Number of parallel trajectories.
        num_belief_particles: int
            Number of particles per rollout's belief.
        stochastic: bool
            If True, sample designs from the policy; otherwise use its mean.

    Returns:
        tuple[Array, Array, Array]
            (returns, observations, designs) with shapes
            ``(num_rollouts,)``, ``(num_rollouts, T+1, obs_dim)``, and
            ``(num_rollouts, T, design_dim)``.
    """
    from rsed.policy import RecurrentGaussPolicy

    is_recurrent = isinstance(policy, RecurrentGaussPolicy)

    obs_dim = init_obs.shape[-1]
    design_dim = policy.dim
    init_obs_batch = jnp.broadcast_to(init_obs, (num_rollouts, *init_obs.shape))

    rng_key, init_key = random.split(rng_key)
    init_keys = random.split(init_key, num_rollouts)
    beliefs = jax.vmap(init_belief, in_axes=(0, None))(init_keys, num_belief_particles)

    obs_cache = jnp.zeros((num_rollouts, num_time_steps + 1, obs_dim)).at[:, 0].set(init_obs_batch)
    design_cache = jnp.zeros((num_rollouts, num_time_steps, design_dim))

    batched_reward_fn = jax.vmap(reward_fn)
    batched_belief_update = jax.vmap(belief_update, in_axes=(0, 0, 0, 0, None))

    init_carry = policy.reset(num_rollouts) if is_recurrent else None
    init_design = jnp.zeros((num_rollouts, design_dim))

    def step(carry, step_key):
        obs, policy_carry, prev_design, beliefs, obs_cache, design_cache, t = carry

        policy_key, dyn_key, upd_key = random.split(step_key, 3)
        if is_recurrent:
            next_carry, design_sample, design_mean = policy.sample(
                policy_key, policy_carry, obs, prev_design
            )
        else:
            _, design_sample, design_mean = policy.sample(policy_key, beliefs, obs)
            next_carry = None
        design = jax.lax.select(stochastic, design_sample, design_mean)

        dyn_keys = random.split(dyn_key, num_rollouts)
        next_obs = dynamics_fn(dyn_keys, obs, design)

        reward = batched_reward_fn(next_obs, beliefs, obs, design)

        obs_cache = obs_cache.at[:, t + 1].set(next_obs)
        design_cache = design_cache.at[:, t].set(design)

        upd_keys = random.split(upd_key, num_rollouts)
        next_beliefs = batched_belief_update(upd_keys, beliefs, obs_cache, design_cache, t + 1)
        return (next_obs, next_carry, design, next_beliefs, obs_cache, design_cache, t + 1), reward

    step_keys = random.split(rng_key, num_time_steps)
    (_, _, _, _, obs_cache, design_cache, _), all_rewards = jax.lax.scan(
        f=step,
        init=(init_obs_batch, init_carry, init_design, beliefs, obs_cache, design_cache, 0),
        xs=step_keys,
    )
    returns = jnp.sum(all_rewards, axis=0)
    return returns, obs_cache, design_cache
