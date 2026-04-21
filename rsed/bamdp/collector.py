"""BAMDP episode collector for off-policy RSAC training.

Rolls out the current policy with inner belief propagation (no outer SMC).
"""

from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp
from jax import Array, random

from rsed.bamdp.replay import Episode
from rsed.envs import BAMDP
from rsed.inference.utils import nominal_log_weights_from_alpha
from rsed.types import Parameters, Policy, PRNGKey


def collect_episode(
    rng_key: PRNGKey,
    env: BAMDP,
    policy: Policy,
    policy_params: Parameters,
    num_belief_particles: int,
    alpha: float,
) -> Episode:
    """Roll out a single episode under the current policy in the BAMDP.

    At each step t:
      1. Sample xi_t ~ pi(. | h_t)
      2. Sample x_{t+1} from predictive dynamics
      3. Compute rho_t = reward_fn(x_{t+1}, belief_t, x_t, xi_t)
      4. Update belief via IBIS step

    Args:
        rng_key: Random key.
        env: BAMDP environment.
        policy: Recurrent design policy.
        policy_params: Frozen policy parameters.
        num_belief_particles: Number of inner belief particles M.
        alpha: Robustness parameter.

    Returns:
        Episode with observations (T+1, obs_dim), designs (T+1, design_dim),
        log_potentials (T,), log_probs (T,).
    """
    num_time_steps = env.num_time_steps
    obs_dim = env.init_obs.shape[-1]
    design_dim = policy.dim

    # Initialise belief
    rng_key, sub_key = random.split(rng_key)
    belief = env.init_belief(sub_key, num_belief_particles)

    # Pre-allocate caches for belief_update (needs full history)
    obs_cache = jnp.zeros((num_time_steps + 1, obs_dim))
    obs_cache = obs_cache.at[0].set(env.init_obs)
    design_cache = jnp.zeros((num_time_steps, design_dim))

    policy_carry = policy.reset(1)
    init_obs = env.init_obs
    init_prev_design = jnp.zeros(design_dim)

    def scan_body(carry, t):
        (rng_key, p_carry, bel, obs, prev_des, o_cache, d_cache) = carry

        # 1. Sample design from policy
        rng_key, sub_key = random.split(rng_key)
        next_p_carry, action, log_prob, _ = policy.sample_and_log_prob(
            sub_key,
            policy_params,
            p_carry,
            obs,
            prev_des,
        )

        # 2. Sample next observation from the *nominal* predictive dynamics.
        #    The belief carries alpha-tilted weights; recover nominal weights
        #    so that dynamics_fn samples theta from the correct posterior.
        nom_log_w, nom_w = nominal_log_weights_from_alpha(bel, alpha)
        nom_bel = bel._replace(log_weights=nom_log_w, weights=nom_w)
        rng_key, sub_key = random.split(rng_key)
        next_obs = env.dynamics_fn(sub_key, nom_bel, obs, action)  # (obs_dim,)

        # 3. Compute log potential rho_t = log Psi_t
        rho = env.reward_fn(next_obs, bel, obs, action)  # scalar

        # 4. Update caches
        time_index = t + 1
        o_cache = o_cache.at[time_index].set(next_obs)
        d_cache = d_cache.at[t].set(action)

        # 5. Update belief via IBIS step
        rng_key, sub_key = random.split(rng_key)
        next_bel = env.belief_update(sub_key, bel, o_cache, d_cache, time_index)

        new_carry = (
            rng_key,
            next_p_carry,
            next_bel,
            next_obs,
            action,
            o_cache,
            d_cache,
        )
        return new_carry, (next_obs, action, rho, log_prob)

    init_carry = (
        rng_key,
        policy_carry,
        belief,
        init_obs,
        init_prev_design,
        obs_cache,
        design_cache,
    )
    time_steps = jnp.arange(num_time_steps, dtype=jnp.int32)

    _, (all_next_obs, all_actions, all_rhos, all_log_probs) = jax.lax.scan(
        scan_body,
        init_carry,
        time_steps,
    )
    # all_next_obs: (T, obs_dim), all_actions: (T, design_dim)
    # all_rhos: (T,), all_log_probs: (T,)

    # Build padded arrays matching the design convention:
    #   observations: (T+1, obs_dim) with observations[0] = init_obs
    #   designs: (T+1, design_dim) with designs[0] = zeros, designs[t+1] = action at step t
    observations = jnp.concatenate([env.init_obs[None], all_next_obs], axis=0)
    designs = jnp.concatenate(
        [jnp.zeros((1, design_dim)), all_actions],
        axis=0,
    )

    return Episode(
        observations=observations,
        designs=designs,
        log_potentials=all_rhos,
        log_probs=all_log_probs,
    )


def collect_episodes(
    rng_key: PRNGKey,
    env: BAMDP,
    policy: Policy,
    policy_params: Parameters,
    num_episodes: int,
    num_belief_particles: int,
    alpha: float,
) -> Episode:
    """Collect multiple episodes in parallel via vmap.

    Args:
        rng_key: Random key.
        env: BAMDP environment.
        policy: Recurrent design policy.
        policy_params: Frozen policy parameters.
        num_episodes: Number of episodes to collect.
        num_belief_particles: Number of inner belief particles M.
        alpha: Robustness parameter.

    Returns:
        Episode batch with leading dimension num_episodes.
    """
    keys = random.split(rng_key, num_episodes)
    return jax.vmap(
        lambda k: collect_episode(
            k,
            env,
            policy,
            policy_params,
            num_belief_particles,
            alpha,
        )
    )(keys)
