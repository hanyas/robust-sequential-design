from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array

from rsed.types import Likelihood, Prior


def log_path_likelihood(
    likelihood: Likelihood,
    theta: Array,
    observations: Array,
    designs: Array,
    time_index: int,
) -> Array:
    init_obs = likelihood.init_obs
    prev_observations = jnp.vstack([init_obs, observations[:-1]])

    def body(acc: Array, xs) -> tuple[Array, None]:
        t, observation, prev_observation, design = xs

        def active_fn(_):
            return acc + likelihood.log_prob(
                next_observation=observation,
                theta=theta,
                observation=prev_observation,
                design=design,
            )

        next_acc = jax.lax.cond(t < time_index, active_fn, lambda _: acc, operand=None)
        return next_acc, None

    final_acc, _ = jax.lax.scan(
        f=body,
        init=jnp.array(0.0),
        xs=(
            jnp.arange(observations.shape[0]),
            observations,
            prev_observations,
            designs,
        ),
    )
    return final_acc


def log_alpha_target(
    alpha: float,
    prior: Prior,
    likelihood: Likelihood,
    theta: Array,
    observations: Array,
    designs: Array,
    time_index: int,
) -> tuple[Array, Array, Array]:
    log_prior = prior.log_prob(theta)
    loglik = log_path_likelihood(
        likelihood=likelihood,
        theta=theta,
        observations=observations,
        designs=designs,
        time_index=time_index,
    )
    return log_prior + alpha * loglik, loglik, log_prior
