"""
Linear pendulum model — generic, tractable, and MDP formulations.
"""

from __future__ import annotations

from typing import Callable

import jax.numpy as jnp
from distrax import Block, MultivariateNormalDiag, ScalarAffine
from jax import Array

from rsed.types import (
    ConjugateLikelihood,
    ExpEnv,
    GaussianPrior,
    GenericLikelihood,
    GenericPrior,
    MDPEnv,
    PRNGKey,
)

# ------------------------------------------------------------------
# Pendulum constants
# ------------------------------------------------------------------

STEP_SIZE = 0.05
DIFFUSION_SCALE = 0.1

INIT_OBS = jnp.array([0.0, 0.0])
PRIOR_MEAN = jnp.array([14.7, 0.0, 3.0])
PRIOR_SCALE = jnp.sqrt(jnp.array([0.1, 0.01, 0.1]))

DESIGN_SCALE = 2.5
DESIGN_SHIFT = 0.0

# MDP reward defaults
GOAL = jnp.array([jnp.pi, 0.0])
OBS_COST = jnp.array([1.0, 0.1])
ACTION_COST = jnp.array([1e-3])


# ------------------------------------------------------------------
# Shared dynamics closures
# ------------------------------------------------------------------


def _make_pendulum_fns(
    step_size: float = STEP_SIZE,
    diffusion_scale: float = DIFFUSION_SCALE,
    design_shift: float = DESIGN_SHIFT,
    design_scale: float = DESIGN_SCALE,
) -> tuple[Callable, Callable, Callable]:
    """Build sample, log_prob, and statistics closures for the pendulum."""
    bijector = Block(ScalarAffine(shift=design_shift, scale=design_scale), ndims=1)

    def _feature(observation: Array, design: Array) -> Array:
        q, dq = observation
        u = bijector.forward(design)
        x = jnp.array([-jnp.sin(q), -dq])
        return jnp.hstack([x, u])

    def _drift(observation: Array, design: Array, theta: Array) -> Array:
        _, dq = observation
        feat = _feature(observation, design)
        return jnp.array([dq, feat @ theta])

    def _noise() -> Array:
        return jnp.array([0.0, diffusion_scale]) + 1e-8

    def _dist(
        observation: Array, design: Array, theta: Array
    ) -> MultivariateNormalDiag:
        loc = observation + step_size * _drift(observation, design, theta)
        scale = jnp.sqrt(step_size) * _noise()
        return MultivariateNormalDiag(loc=loc, scale_diag=scale)

    def sample_obs(
        rng_key: PRNGKey,
        theta: Array,
        observation: Array,
        design: Array,
    ) -> Array:
        return _dist(observation, design, theta).sample(seed=rng_key)

    def log_prob(
        next_observation: Array,
        theta: Array,
        observation: Array,
        design: Array,
    ) -> Array:
        return _dist(observation, design, theta).log_prob(next_observation)

    def statistics(observation: Array, design: Array) -> tuple[Array, Array, Array]:
        _, dq = observation
        feat = _feature(observation, design)
        H = step_size * jnp.stack([jnp.zeros_like(feat), feat])
        h = observation + step_size * jnp.array([dq, 0.0])
        R = step_size * jnp.diag(_noise() ** 2)
        return H, h, R

    return sample_obs, log_prob, statistics


# ------------------------------------------------------------------
# Generic experiment  (opaque callables)
# ------------------------------------------------------------------


def create_linear_exp(horizon: int = 50) -> ExpEnv:
    """Create a generic (non-tractable) pendulum experiment."""

    def _prior() -> MultivariateNormalDiag:
        return MultivariateNormalDiag(
            loc=PRIOR_MEAN,
            scale_diag=PRIOR_SCALE,
        )

    def sample_prior(rng_key: PRNGKey, sample_shape: tuple[int, ...]) -> Array:
        return _prior().sample(seed=rng_key, sample_shape=sample_shape)

    def log_prior(theta: Array) -> Array:
        return _prior().log_prob(theta)

    sample_obs, log_prob, _ = _make_pendulum_fns()

    prior = GenericPrior(sample=sample_prior, log_prob=log_prior)
    likelihood = GenericLikelihood(
        obs_dim=2,
        theta_dim=3,
        design_dim=1,
        init_obs=INIT_OBS,
        sample=sample_obs,
        log_prob=log_prob,
    )

    return ExpEnv(
        name="linear",
        obs_dim=2,
        theta_dim=3,
        design_dim=1,
        horizon=horizon,
        prior=prior,
        likelihood=likelihood,
    )


# ------------------------------------------------------------------
# Tractable experiment  (exposes linear-Gaussian structure)
# ------------------------------------------------------------------


def create_conjugate_linear_exp(horizon: int = 50) -> ExpEnv:
    """Create a tractable (Kalman-compatible) pendulum experiment."""
    sample_obs, log_prob, statistics = _make_pendulum_fns()

    prior = GaussianPrior(
        mean=PRIOR_MEAN,
        cov=jnp.diag(PRIOR_SCALE**2),
    )
    likelihood = ConjugateLikelihood(
        obs_dim=2,
        theta_dim=3,
        design_dim=1,
        init_obs=INIT_OBS,
        sample=sample_obs,
        log_prob=log_prob,
        statistics=statistics,
    )

    return ExpEnv(
        name="linear",
        obs_dim=2,
        theta_dim=3,
        design_dim=1,
        horizon=horizon,
        prior=prior,
        likelihood=likelihood,
    )


# ------------------------------------------------------------------
# MDP environment  (fully-observed control with known theta)
# ------------------------------------------------------------------


def create_linear_mdp(
    theta: Array,
    horizon: int = 100,
    goal: Array = GOAL,
    obs_cost: Array = OBS_COST,
    action_cost: Array = ACTION_COST,
) -> MDPEnv:
    """Create a fully-observed pendulum MDP with known parameters."""
    sample_obs, _, _ = _make_pendulum_fns()

    def dynamics_fn(rng_key: PRNGKey, observation: Array, design: Array) -> Array:
        return sample_obs(rng_key, theta, observation, design)

    def _wrap_angle(q: Array) -> Array:
        return q % (2.0 * jnp.pi)

    def reward_fn(observation: Array, design: Array) -> Array:
        q, dq = observation
        x = jnp.array([_wrap_angle(q), dq])
        return -0.5 * (
            jnp.sum(obs_cost * jnp.square(x - goal))
            + jnp.sum(action_cost * jnp.square(design))
        )

    return MDPEnv(
        name="linear",
        obs_dim=2,
        design_dim=1,
        horizon=horizon,
        init_obs=INIT_OBS,
        dynamics_fn=dynamics_fn,
        reward_fn=reward_fn,
    )
