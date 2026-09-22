"""Reusable parameter priors shared by state-space models."""

from __future__ import annotations

from typing import NamedTuple

import distrax
import jax.numpy as jnp
from distrax import Block
from distrax import Categorical
from distrax import Lambda
from distrax import MixtureSameFamily
from distrax import MultivariateNormalFullCovariance
from distrax import Transformed
from jax import Array

from robayesed.types import KalmanBelief


class GaussianPrior(NamedTuple):
    r"""Gaussian prior $p(\theta) = \mathcal{N}(\mu, \Sigma)$."""

    mean: Array
    cov: Array

    def _dist(self) -> MultivariateNormalFullCovariance:
        return MultivariateNormalFullCovariance(
            loc=self.mean,
            covariance_matrix=self.cov,
        )

    def log_prob(self, theta: Array) -> Array:
        return self._dist().log_prob(theta)

    def sample(self, rng_key: Array, sample_shape: tuple[int, ...]) -> Array:
        return self._dist().sample(seed=rng_key, sample_shape=sample_shape)

    def to_belief(self) -> KalmanBelief:
        return KalmanBelief(mean=self.mean, cov=self.cov)


class GaussianMixturePrior(NamedTuple):
    r"""Finite Gaussian-mixture prior with full component covariances."""

    log_weights: Array
    means: Array
    covs: Array

    def _dist(self) -> MixtureSameFamily:
        return MixtureSameFamily(
            mixture_distribution=Categorical(logits=self.log_weights),
            components_distribution=MultivariateNormalFullCovariance(
                loc=self.means,
                covariance_matrix=self.covs,
            ),
        )

    def log_prob(self, theta: Array) -> Array:
        return self._dist().log_prob(theta)

    def sample(self, rng_key: Array, sample_shape: tuple[int, ...]) -> Array:
        return self._dist().sample(seed=rng_key, sample_shape=sample_shape)


class LogNormalPrior(NamedTuple):
    r"""Log-normal prior $\theta = \exp(z)$ with $z \sim \mathcal{N}(\mu, \Sigma)$."""

    log_mean: Array
    log_cov: Array

    def _dist(self) -> Transformed:
        base = distrax.MultivariateNormalFullCovariance(
            loc=self.log_mean,
            covariance_matrix=self.log_cov,
        )
        bijector = Block(Lambda(jnp.exp), ndims=1)
        return Transformed(distribution=base, bijector=bijector)

    def log_prob(self, theta: Array) -> Array:
        return self._dist().log_prob(theta)

    def sample(self, rng_key: Array, sample_shape: tuple[int, ...]) -> Array:
        return self._dist().sample(seed=rng_key, sample_shape=sample_shape)
