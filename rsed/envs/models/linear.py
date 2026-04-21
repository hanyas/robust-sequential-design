"""Linear-Gaussian generative model with affine design transform."""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import distrax
import jax.numpy as jnp
from distrax import Block, MultivariateNormalDiag, ScalarAffine
from jax import Array

from rsed.types import GaussianBelief, PRNGKey


class GaussianPrior(NamedTuple):
    r"""Gaussian prior $p(\theta) = \mathcal{N}(\mu, \Sigma)$."""

    mean: Array
    cov: Array

    def _dist(self) -> distrax.MultivariateNormalFullCovariance:
        return distrax.MultivariateNormalFullCovariance(
            loc=self.mean,
            covariance_matrix=self.cov,
        )

    def log_prob(self, theta: Array) -> Array:
        return self._dist().log_prob(theta)

    def sample(self, rng_key: PRNGKey, sample_shape: tuple[int, ...]) -> Array:
        return self._dist().sample(seed=rng_key, sample_shape=sample_shape)

    def to_belief(self) -> GaussianBelief:
        return GaussianBelief(mean=self.mean, cov=self.cov)


class LinearGaussianLikelihood(NamedTuple):
    step_size: float = 0.05
    noise_scale: float = 0.1
    design_shift: float = 0.0
    design_scale: float = 2.5
    obs_dim: int = 2
    design_dim: int = 1
    param_dim: int = 3

    def _bijector(self):
        return Block(ScalarAffine(shift=self.design_shift, scale=self.design_scale), ndims=1)

    def _feature(self, obs: Array, design: Array) -> Array:
        q, dq = obs
        u = self._bijector().forward(design)
        return jnp.hstack([jnp.array([-jnp.sin(q), -dq]), u])

    def _drift(self, theta: Array, obs: Array, design: Array) -> Array:
        _, dq = obs
        return jnp.array([dq, self._feature(obs, design) @ theta])

    def _noise_std(self) -> Array:
        return jnp.array([0.0, self.noise_scale]) + 1e-8

    def _dist(self, theta: Array, obs: Array, design: Array) -> MultivariateNormalDiag:
        loc = obs + self.step_size * self._drift(theta, obs, design)
        scale = jnp.sqrt(self.step_size) * self._noise_std()
        return MultivariateNormalDiag(loc=loc, scale_diag=scale)

    @partial(jnp.vectorize, signature="(k),(p),(o),(d)->(o)", excluded={0})
    def sample(self, rng_key: PRNGKey, theta: Array, obs: Array, design: Array) -> Array:
        return self._dist(theta, obs, design).sample(seed=rng_key)

    @partial(jnp.vectorize, signature="(o),(p),(o),(d)->()", excluded={0})
    def log_prob(self, next_obs: Array, theta: Array, obs: Array, design: Array) -> Array:
        return self._dist(theta, obs, design).log_prob(next_obs)

    def statistics(self, obs: Array, design: Array) -> tuple[Array, Array, Array]:
        _, dq = obs
        feat = self._feature(obs, design)
        H = self.step_size * jnp.stack([jnp.zeros_like(feat), feat])
        h = obs + self.step_size * jnp.array([dq, 0.0])
        R = self.step_size * jnp.diag(self._noise_std() ** 2)
        return H, h, R
