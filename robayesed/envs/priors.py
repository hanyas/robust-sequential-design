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
    """Multivariate Gaussian prior with full covariance."""

    mean: Array
    cov: Array

    def _dist(self) -> MultivariateNormalFullCovariance:
        """Underlying distrax distribution."""
        return MultivariateNormalFullCovariance(
            loc=self.mean,
            covariance_matrix=self.cov,
        )

    def log_prob(self, theta: Array) -> Array:
        """Evaluate the prior log density.

        Args:
            theta: Array
                Parameters, shape (..., param_dim).

        Returns:
            Array
                Log density, shape (...).
        """
        return self._dist().log_prob(theta)

    def sample(self, rng_key: Array, sample_shape: tuple[int, ...]) -> Array:
        """Draw parameters from the prior.

        Args:
            rng_key: Array
                Random key.
            sample_shape: tuple[int, ...]
                Leading shape of the draw.

        Returns:
            Array
                Parameters, shape (*sample_shape, param_dim).
        """
        return self._dist().sample(seed=rng_key, sample_shape=sample_shape)

    def to_belief(self) -> KalmanBelief:
        """Convert the prior into a Gaussian belief.

        Returns:
            KalmanBelief
                Belief with the prior mean and covariance.
        """
        return KalmanBelief(mean=self.mean, cov=self.cov)


class GaussianMixturePrior(NamedTuple):
    """Finite Gaussian-mixture prior with full component covariances.

    Attributes:
        log_weights: Array
            Unnormalised component log-weights, shape (K,).
        means: Array
            Component means, shape (K, param_dim).
        covs: Array
            Component covariances, shape (K, param_dim, param_dim).
    """

    log_weights: Array
    means: Array
    covs: Array

    def _dist(self) -> MixtureSameFamily:
        """Underlying distrax distribution."""
        return MixtureSameFamily(
            mixture_distribution=Categorical(logits=self.log_weights),
            components_distribution=MultivariateNormalFullCovariance(
                loc=self.means,
                covariance_matrix=self.covs,
            ),
        )

    def log_prob(self, theta: Array) -> Array:
        """Evaluate the prior log density.

        Args:
            theta: Array
                Parameters, shape (..., param_dim).

        Returns:
            Array
                Log density, shape (...).
        """
        return self._dist().log_prob(theta)

    def sample(self, rng_key: Array, sample_shape: tuple[int, ...]) -> Array:
        """Draw parameters from the prior.

        Args:
            rng_key: Array
                Random key.
            sample_shape: tuple[int, ...]
                Leading shape of the draw.

        Returns:
            Array
                Parameters, shape (*sample_shape, param_dim).
        """
        return self._dist().sample(seed=rng_key, sample_shape=sample_shape)


class LogNormalPrior(NamedTuple):
    """Log-normal prior whose elementwise log is Gaussian with mean ``log_mean`` and covariance ``log_cov``."""

    log_mean: Array
    log_cov: Array

    def _dist(self) -> Transformed:
        """Underlying distrax distribution."""
        base = distrax.MultivariateNormalFullCovariance(
            loc=self.log_mean,
            covariance_matrix=self.log_cov,
        )
        bijector = Block(Lambda(jnp.exp), ndims=1)
        return Transformed(distribution=base, bijector=bijector)

    def log_prob(self, theta: Array) -> Array:
        """Evaluate the prior log density.

        Args:
            theta: Array
                Parameters, shape (..., param_dim).

        Returns:
            Array
                Log density, shape (...).
        """
        return self._dist().log_prob(theta)

    def sample(self, rng_key: Array, sample_shape: tuple[int, ...]) -> Array:
        """Draw parameters from the prior.

        Args:
            rng_key: Array
                Random key.
            sample_shape: tuple[int, ...]
                Leading shape of the draw.

        Returns:
            Array
                Parameters, shape (*sample_shape, param_dim).
        """
        return self._dist().sample(seed=rng_key, sample_shape=sample_shape)
