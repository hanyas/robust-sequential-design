"""
Score-climbing policy optimization for the BA-MDP formulation of robust
sequential experimental design.
"""

from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp
from jax import random, Array
from flax.training.train_state import TrainState

from rsed.bamdp.smc import smc_for_bamdp
from rsed.inference.utils import systematic_resampling
from rsed.mdp.smc import backward_tracing
from rsed.policies import train_gauss_recurrent_policy
from rsed.types import Policy, PRNGKey
from rsed.utils import batch_data


def score_climbing(
    rng_key: PRNGKey,
    alpha: float,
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
        num_epochs: int
            Number of E-M iterations.
        env: BAMDPEnv
            Belief-augmented MDP environment.
        num_history_particles: int
            Number of history particles N.
        num_belief_particles: int
            Number of belief particles M.
        batch_size: int
            Mini-batch size for M-step gradient updates.
        alpha: float
            Robustness parameter in (0, 1].
        policy: Policy
            Design policy.
        learner: TrainState
            Flax train state wrapping policy params and optimiser.
        tempering: float
            Inverse temperature on the log potential.
        slew_rate: float
            Penalty on design changes $\|\xi_t - \xi_{t-1}\|^2$.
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
        history = smc_for_bamdp(
            rng_key=sub_key,
            alpha=alpha,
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
        particles = backward_tracing(rng_key=sub_key, history=history, resample_fn=resample_fn)

        # --- M-step: maximise policy log-prob on sampled trajectories ---
        total_loss = 0.0

        rng_key, sub_key = random.split(rng_key)
        batch_indices = batch_data(sub_key, num_history_particles, batch_size)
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
