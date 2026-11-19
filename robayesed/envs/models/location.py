"""Location-finding experiment from [Foster et al., 2019](https://arxiv.org/pdf/1903.05480)."""

from __future__ import annotations

from functools import partial
from typing import Callable
from typing import NamedTuple

import distrax
import jax.numpy as jnp
from distrax import Block
from distrax import ScalarAffine
from jax import Array

from robayesed.envs.priors import GaussianPrior
from robayesed.inference.types import Kernel
from robayesed.inference.weights import systematic_resampling

_DESIGN_SHIFT = 0.0
_DESIGN_SCALE = 4.0
_OBSERVATION_LOW = -3.0
_OBSERVATION_HIGH = 10.0


class LocationLikelihood(NamedTuple):
    """Location finding: noisy log intensity of ``num_sources`` inverse-power point sources.

    Parameters are the flattened source coordinates; designs scale by 4 to the measurement location.
    """

    obs_dim: int = 1
    param_dim: int = 4
    design_dim: int = 2
    num_sources: int = 2
    base: float = 0.1
    amplitude: float = 1.0
    smoothing: float = 1e-4
    noise_scale: float = 0.5
    exponent: float = 2.0

    def _bijector(self):
        """Affine map from normalised designs to the measurement location."""
        return Block(ScalarAffine(shift=_DESIGN_SHIFT, scale=_DESIGN_SCALE), ndims=1)

    def physical_design(self, design: Array) -> Array:
        """Measurement location of a normalised design.

        Args:
            design: Array
                Normalised designs, shape (..., design_dim).

        Returns:
            Array
                Measurement locations, shape (..., design_dim).
        """
        return self._bijector().forward(design)

    def mean(self, theta: Array, design: Array) -> Array:
        """Noise-free mean of the observation, the log of the total intensity.

        Args:
            theta: Array
                Flattened source coordinates, shape (param_dim,).
            design: Array
                Normalised design, shape (design_dim,).

        Returns:
            Array
                Mean log intensity, a scalar.
        """
        return jnp.log(self._intensity(theta, design))

    def _intensity(self, theta: Array, design: Array) -> Array:
        """Total signal intensity at the measurement location."""
        u = self.physical_design(design)
        sources = theta.reshape(self.num_sources, self.design_dim)
        sq_dist = jnp.sum((sources - u) ** 2, axis=-1)
        distance_power = sq_dist ** (self.exponent / 2.0)
        return self.base + jnp.sum(self.amplitude / (self.smoothing + distance_power))

    def _dist(self, theta: Array, obs: Array, design: Array) -> distrax.Normal:
        """Gaussian distribution of the log-intensity observation."""
        return distrax.Normal(loc=self.mean(theta, design), scale=self.noise_scale)

    def init(self, rng_key: Array) -> Array:
        """Return the initial observation.

        Args:
            rng_key: Array
                Unused random key.

        Returns:
            Array
                Zero observation, shape (1,).
        """
        return jnp.zeros(1)

    @partial(jnp.vectorize, signature="(k),(p),(o),(d)->(o)", excluded={0})
    def sample(self, rng_key: Array, theta: Array, obs: Array, design: Array) -> Array:
        """Sample the next observation, broadcasting over leading axes.

        Args:
            rng_key: Array
                Random key, broadcast against the other inputs.
            theta: Array
                Parameters, shape (..., param_dim).
            obs: Array
                Unused current observation, shape (..., obs_dim).
            design: Array
                Normalised design, shape (..., design_dim).

        Returns:
            Array
                Next observation, shape (..., obs_dim).
        """
        y = self._dist(theta, obs, design).sample(seed=rng_key)
        return jnp.atleast_1d(y)

    @partial(jnp.vectorize, signature="(o),(p),(o),(d)->()", excluded={0})
    def log_prob(self, next_obs: Array, theta: Array, obs: Array, design: Array) -> Array:
        """Log density of the next observation, broadcasting over leading axes.

        Args:
            next_obs: Array
                Next observation, shape (..., obs_dim).
            theta: Array
                Parameters, shape (..., param_dim).
            obs: Array
                Unused current observation, shape (..., obs_dim).
            design: Array
                Normalised design, shape (..., design_dim).

        Returns:
            Array
                Log density, shape (...).
        """
        return self._dist(theta, obs, design).log_prob(next_obs[0])


_DEFAULT_DIM = 2
_DEFAULT_NUM_SOURCES = 2
_DEFAULT_PARAM_DIM = _DEFAULT_NUM_SOURCES * _DEFAULT_DIM
_DEFAULT_PRIOR_MEAN = jnp.zeros(_DEFAULT_PARAM_DIM)
_DEFAULT_PRIOR_COV = jnp.eye(_DEFAULT_PARAM_DIM)


def create_location_ssm(exponent: float = 2.0, noise_scale: float = 0.5, *, prior=None):
    """Location-finding state-space model with the default Gaussian prior.

    Args:
        exponent: float
            Power of the source distance; ``2.0`` reproduces the original task.
        noise_scale: float
            Observation noise standard deviation.
        prior: Prior | None
            Source-coordinate prior; ``None`` uses the four-dimensional standard Gaussian.

    Returns:
        SSM
            Likelihood, prior, and observation normalizer.
    """
    from robayesed.envs.types import SSM
    from robayesed.envs.types import Normalizer

    return SSM(
        likelihood=LocationLikelihood(exponent=exponent, noise_scale=noise_scale),
        prior=GaussianPrior(mean=_DEFAULT_PRIOR_MEAN, cov=_DEFAULT_PRIOR_COV) if prior is None else prior,
        normalizer=Normalizer(low=_OBSERVATION_LOW, high=_OBSERVATION_HIGH),
    )


def create_location_bamdp(
    kernel: Kernel,
    num_particles: int = 128,
    ess_threshold: float = 0.75,
    resample_fn: Callable = systematic_resampling,
    exponent: float = 2.0,
    noise_scale: float = 0.5,
    *,
    prior=None,
):
    """Location-finding BA-MDP with an SMC belief and robust info-gain reward.

    Args:
        kernel: Kernel
            Rejuvenation move kernel for the inner SMC belief.
        num_particles: int
            Inner belief particles ``M``.
        ess_threshold: float
            ESS fraction triggering the inner resample-move step.
        resample_fn: Callable
            Resampling function for the belief particles.
        exponent: float
            Power of the source distance; ``2.0`` reproduces the original task.
        noise_scale: float
            Observation noise standard deviation.
        prior: Prior | None
            Source-coordinate prior; ``None`` uses the four-dimensional standard Gaussian.

    Returns:
        BAMDP
            Belief dynamics, robust info-gain reward, and observation
            normalizer bundled for training.
    """
    from robayesed.envs.factories import create_smc_bamdp

    return create_smc_bamdp(
        create_location_ssm(exponent=exponent, noise_scale=noise_scale, prior=prior),
        kernel=kernel,
        ess_threshold=ess_threshold,
        resample_fn=resample_fn,
        num_particles=num_particles,
    )
