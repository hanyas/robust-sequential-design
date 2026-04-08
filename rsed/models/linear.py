"""
Linear pendulum model — generic and tractable formulations.
"""

from __future__ import annotations

import jax.numpy as jnp
from distrax import Block, MultivariateNormalDiag, ScalarAffine
from jax import Array

from rsed.config import LinearConfig
from rsed.types import (
    Experiment,
    GaussianPrior,
    GenericLikelihood,
    GenericPrior,
    PRNGKey,
    TractableExperiment,
    TractableLikelihood,
)


def _make_pendulum_fns(config: LinearConfig):
    """Shared closures for both formulations."""
    step_size = config.step_size
    bijector = Block(
        ScalarAffine(shift=config.design_shift, scale=config.design_scale), ndims=1
    )

    def feature(observation: Array, design: Array) -> Array:
        q, dq = observation
        u = bijector.forward(design)
        x = jnp.array([-jnp.sin(q), -dq])
        return jnp.hstack([x, u])

    def drift(observation: Array, design: Array, theta: Array) -> Array:
        _, dq = observation
        return jnp.array([dq, feature(observation, design) @ theta])

    def noise_std() -> Array:
        return jnp.array([0.0, config.diffusion_scale]) + 1e-8

    def sample_obs(
        rng_key: PRNGKey, theta: Array, observation: Array, design: Array
    ) -> Array:
        loc = observation + step_size * drift(observation, design, theta)
        scale = jnp.sqrt(step_size) * noise_std()
        return MultivariateNormalDiag(loc=loc, scale_diag=scale).sample(seed=rng_key)

    def log_prob(
        next_observation: Array, theta: Array, observation: Array, design: Array
    ) -> Array:
        loc = observation + step_size * drift(observation, design, theta)
        scale = jnp.sqrt(step_size) * noise_std()
        return MultivariateNormalDiag(loc=loc, scale_diag=scale).log_prob(
            next_observation
        )

    def statistics(observation: Array, design: Array) -> tuple[Array, Array, Array]:
        _, dq = observation
        feat = feature(observation, design)
        H = step_size * jnp.stack([jnp.zeros_like(feat), feat])  # (2, 3)
        h = observation + step_size * jnp.array([dq, 0.0])  # (2,)
        R = step_size * jnp.diag(noise_std() ** 2)  # (2, 2)
        return H, h, R

    return sample_obs, log_prob, statistics


# ============================================================
# Generic formulation  (opaque callables)
# ============================================================


def create_linear_model(config: LinearConfig) -> Experiment:
    prior_mean = config.prior_mean
    prior_scale = config.prior_scale

    def sample_prior(rng_key: PRNGKey, sample_shape: tuple[int, ...]) -> Array:
        return MultivariateNormalDiag(loc=prior_mean, scale_diag=prior_scale).sample(
            seed=rng_key, sample_shape=sample_shape
        )

    def log_prior(theta: Array) -> Array:
        return MultivariateNormalDiag(loc=prior_mean, scale_diag=prior_scale).log_prob(
            theta
        )

    sample_obs, log_prob, _ = _make_pendulum_fns(config)

    horizon = config.horizon
    init_obs = config.init_obs

    prior = GenericPrior(sample=sample_prior, log_prob=log_prior)
    likelihood = GenericLikelihood(
        obs_dim=2,
        theta_dim=3,
        design_dim=1,
        init_obs=init_obs,
        sample=sample_obs,
        log_prob=log_prob,
    )

    return Experiment(
        name="linear",
        obs_dim=2,
        theta_dim=3,
        design_dim=1,
        horizon=horizon,
        prior=prior,
        likelihood=likelihood,
    )


# ============================================================
# Tractable formulation  (exposes linear-Gaussian structure)
# ============================================================


def create_tractable_linear_model(config: LinearConfig) -> TractableExperiment:
    sample_obs, log_prob, statistics = _make_pendulum_fns(config)

    horizon = config.horizon
    init_obs = config.init_obs

    prior = GaussianPrior(
        mean=config.prior_mean,
        cov=jnp.diag(config.prior_scale**2),
    )

    likelihood = TractableLikelihood(
        obs_dim=2,
        theta_dim=3,
        design_dim=1,
        init_obs=init_obs,
        sample=sample_obs,
        log_prob=log_prob,
        statistics=statistics,
    )

    return TractableExperiment(
        name="tractable_linear",
        obs_dim=2,
        theta_dim=3,
        design_dim=1,
        horizon=horizon,
        prior=prior,
        likelihood=likelihood,
    )
