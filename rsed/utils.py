from __future__ import annotations

from typing import Any, TypeVar

import jax
import jax.numpy as jnp
from jax import Array, random

from rsed.types import BAMDPReward, BeliefDynamics, Dynamics, MDPReward, PRNGKey

T = TypeVar("T")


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


def policy_evaluation_for_mdp(
    rng_key: PRNGKey,
    policy: Any,
    init_obs: Array,
    dynamics: Dynamics,
    reward_fn: MDPReward,
    num_time_steps: int,
    num_rollouts: int,
    stochastic: bool = False,
) -> tuple[Array, Array, Array]:
    """Roll out ``num_rollouts`` parallel trajectories under a recurrent policy.

    The rollouts are batched directly: the initial carry, design, and
    observation are broadcast along a leading axis and the scan advances all
    trajectories in lockstep.

    Args:
        rng_key: PRNGKey
            Random key.
        policy: Any
            Recurrent policy exposing
            ``mean(carry, observation, design) -> (next_carry, design)`` and
            ``sample(rng_key, carry, observation, design) -> (next_carry, design, _)``.
        init_obs: Array
            Initial observation, shape ``(obs_dim,)``.
        dynamics: Dynamics
            Sample-able transition; ``dynamics.sample(keys, obs, design)``
            advances the state batched over the leading axis.
        reward_fn: MDPReward
            ``reward_fn(obs, design) -> reward`` batched over the leading
            axis.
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
        next_obs = dynamics.sample(dyn_keys, obs, design)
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
    true_dynamics: Dynamics,
    belief_dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    alpha: float,
    num_time_steps: int,
    num_rollouts: int,
    stochastic: bool = False,
) -> tuple[Array, Array, Array]:
    """Roll out ``num_rollouts`` parallel trajectories under a POMDP policy.

    Dispatches on the policy type: a ``RecurrentGaussPolicy`` is rolled out
    by carrying its GRU state, while a ``BeliefGaussPolicy`` is rolled out
    by conditioning on the per-rollout SMC belief. In both cases an SMC
    belief is tracked per rollout via ``belief_dynamics`` so that the
    BA-MDP ``reward_fn`` (which depends on the belief) can be evaluated
    along the trajectory. Transitions are simulated from
    ``true_dynamics`` (typically a fixed-parameter MDP-style transition).

    Args:
        rng_key: PRNGKey
            Random key.
        policy: Any
            Either a ``RecurrentGaussPolicy`` or a ``BeliefGaussPolicy``.
        init_obs: Array
            Initial observation, shape ``(obs_dim,)``.
        true_dynamics: Dynamics
            Sample-able transition used to simulate ground-truth
            observations along the trajectory.
        belief_dynamics: BeliefDynamics
            Belief-conditioned transition providing ``init_belief`` and
            ``update_belief`` for the per-rollout SMC belief.
        reward_fn: BAMDPReward
            ``reward_fn(next_obs, belief, obs, design) -> reward``,
            broadcast over the leading rollout axis.
        num_time_steps: int
            Trajectory length T.
        num_rollouts: int
            Number of parallel trajectories.
        stochastic: bool
            If True, sample designs from the policy; otherwise use its mean.

    Returns:
        tuple[Array, Array, Array]
            (returns, observations, designs) with shapes
            ``(num_rollouts,)``, ``(num_rollouts, T+1, obs_dim)``, and
            ``(num_rollouts, T, design_dim)``.
    """
    from rsed.policy import RecurrentGaussPolicy, UniformPolicy

    is_recurrent = isinstance(policy, (RecurrentGaussPolicy, UniformPolicy))

    obs_dim = init_obs.shape[-1]
    design_dim = policy.dim

    init_obs_batch = jnp.broadcast_to(init_obs, (num_rollouts, *init_obs.shape))

    rng_key, init_key = random.split(rng_key)
    init_keys = random.split(init_key, num_rollouts)
    beliefs = jax.vmap(belief_dynamics.init_belief)(init_keys)

    obs_cache = jnp.zeros((num_rollouts, num_time_steps + 1, obs_dim)).at[:, 0].set(init_obs_batch)
    design_cache = jnp.zeros((num_rollouts, num_time_steps, design_dim))

    init_carry = policy.reset(num_rollouts) if is_recurrent else None
    init_design = jnp.zeros((num_rollouts, design_dim))

    def step(carry, step_key):
        obs, policy_carry, prev_design, beliefs, obs_cache, design_cache, t = carry

        policy_key, dyn_key, upd_key = random.split(step_key, 3)
        if is_recurrent:
            next_carry, design_sample, design_mean = policy.sample(policy_key, policy_carry, obs, prev_design)
        else:
            _, design_sample, design_mean = policy.sample(policy_key, beliefs, obs)
            next_carry = None
        design = jax.lax.select(stochastic, design_sample, design_mean)

        dyn_keys = random.split(dyn_key, num_rollouts)
        next_obs = true_dynamics.sample(dyn_keys, obs, design)

        reward = reward_fn(next_obs, alpha, beliefs, obs, design)

        obs_cache = obs_cache.at[:, t + 1].set(next_obs)
        design_cache = design_cache.at[:, t].set(design)

        upd_keys = random.split(upd_key, num_rollouts)
        next_beliefs = belief_dynamics.update_belief(upd_keys, alpha, beliefs, obs_cache, design_cache, t + 1)
        return (next_obs, next_carry, design, next_beliefs, obs_cache, design_cache, t + 1), reward

    step_keys = random.split(rng_key, num_time_steps)
    (_, _, _, _, obs_cache, design_cache, _), all_rewards = jax.lax.scan(
        f=step,
        init=(init_obs_batch, init_carry, init_design, beliefs, obs_cache, design_cache, 0),
        xs=step_keys,
    )
    returns = jnp.sum(all_rewards, axis=0)
    return returns, obs_cache, design_cache
