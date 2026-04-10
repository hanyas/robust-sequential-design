"""
Score-climbing policy optimization for MDPs.
"""

from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp
from flax.training.train_state import TrainState
from jax import Array, random

from rsed.mdp.smc import backward_tracing, smc_for_mdp
from rsed.inference.utils import systematic_resampling
from rsed.policies import train_gauss_recurrent_policy
from rsed.types import Policy, PRNGKey
from rsed.utils import batch_data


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
