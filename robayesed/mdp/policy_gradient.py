"""Policy gradient for fully-observed MDPs: SMC E-step and policy-gradient M-step on the tempered path measure."""

from __future__ import annotations

from typing import Callable

import jax
import optax
from flax import nnx
from jax import Array
from jax import random

from robayesed.inference.weights import systematic_resampling
from robayesed.mdp._smc_core import backward_tracing
from robayesed.mdp._smc_core import smc_for_mdp
from robayesed.policy.recurrent import GaussRecurrentPolicy
from robayesed.policy.recurrent import train_gauss_recurrent_policy
from robayesed.types import Dynamics
from robayesed.types import MDPReward
from robayesed.utils import batch_data


def policy_gradient(
    rng_key: Array,
    policy: GaussRecurrentPolicy,
    dynamics: Dynamics,
    reward_fn: MDPReward,
    *,
    temperature: float,
    num_time_steps: int,
    num_particles: int,
    ess_threshold: float = 0.75,
    resample_fn: Callable = systematic_resampling,
    num_epochs: int,
    policy_batch_size: int,
    policy_learning_rate: float = 3e-4,
    evaluation_callback: Callable | None = None,
) -> GaussRecurrentPolicy:
    """Policy-gradient loop (score-climbing / inclusive-KL M-step): alternate SMC (E) and policy gradient (M).

    Args:
        rng_key: Array
            Random key.
        policy: GaussRecurrentPolicy
            Recurrent policy, updated in place.
        dynamics: Dynamics
            Sample-able transition.
        reward_fn: MDPReward
            ``reward_fn(obs, design) -> reward``.
        temperature: float
            Inverse temperature.
        num_time_steps: int
            Trajectory length T.
        num_particles: int
            SMC particle count N.
        ess_threshold: float
            Adaptive resampling threshold.
        resample_fn: Callable
            Resampling strategy.
        num_epochs: int
            Number of E-M iterations.
        policy_batch_size: int
            Mini-batch size for M-step gradient updates.
        policy_learning_rate: float
            Adam learning rate for the policy M-step.
        evaluation_callback: Callable | None
            Optional ``fn(epoch)`` called initially as ``fn(0)`` and after
            each completed epoch.

    Returns:
        GaussRecurrentPolicy
            The updated policy module.
    """
    optimizer = nnx.Optimizer(policy, optax.adamw(policy_learning_rate), wrt=nnx.Param)

    if evaluation_callback is not None:
        evaluation_callback(0)

    for epoch in range(num_epochs):
        # --- E-step: SMC forward sweep ---
        rng_key, sub_key = random.split(rng_key, 2)
        history = smc_for_mdp(
            rng_key=sub_key,
            policy=policy,
            dynamics=dynamics,
            reward_fn=reward_fn,
            temperature=temperature,
            num_time_steps=num_time_steps,
            num_particles=num_particles,
            ess_threshold=ess_threshold,
            resample_fn=resample_fn,
        )

        rng_key, sub_key = random.split(rng_key)
        particles = backward_tracing(rng_key=sub_key, history=history, resample_fn=resample_fn)

        # --- M-step: maximise policy log-prob on sampled data ---
        rng_key, sub_key = random.split(rng_key)
        batch_indices = batch_data(sub_key, num_particles, policy_batch_size)
        for batch_idx in batch_indices:
            designs = jax.tree.map(lambda x: x[:, batch_idx], particles.designs)
            observations = jax.tree.map(lambda x: x[:, batch_idx], particles.observations)

            train_gauss_recurrent_policy(
                policy=policy,
                optimizer=optimizer,
                observations=observations,
                designs=designs,
            )

        if evaluation_callback is not None:
            evaluation_callback(epoch + 1)

    return policy
