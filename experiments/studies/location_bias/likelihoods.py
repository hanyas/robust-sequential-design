"""Calibration-bias misspecification for the source-finding model."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial

import distrax
import jax.numpy as jnp
from jax import Array

from robayesed.envs.models.location import LocationLikelihood


@dataclass(frozen=True)
class BiasedLocationLikelihood:
    """Location likelihood whose log-intensity observations carry a fixed calibration bias.

    The bias is not inferred; it scales intensity readings without changing the source field.

    Attributes:
        likelihood: LocationLikelihood
            Assumed likelihood providing the source field and noise scale.
        observation_bias: float
            Finite offset added to the mean log intensity.
    """

    likelihood: LocationLikelihood
    observation_bias: float = 0.0

    def __post_init__(self):
        """Reject a non-finite bias."""
        if not math.isfinite(self.observation_bias):
            raise ValueError("observation_bias must be finite")

    @property
    def obs_dim(self):
        """Observation dimension of the wrapped likelihood."""
        return self.likelihood.obs_dim

    @property
    def param_dim(self):
        """Parameter dimension of the wrapped likelihood."""
        return self.likelihood.param_dim

    @property
    def design_dim(self):
        """Design dimension of the wrapped likelihood."""
        return self.likelihood.design_dim

    @property
    def num_sources(self):
        """Number of sources of the wrapped likelihood."""
        return self.likelihood.num_sources

    @property
    def noise_scale(self):
        """Observation noise scale of the wrapped likelihood."""
        return self.likelihood.noise_scale

    def physical_design(self, design: Array) -> Array:
        """Measurement location of a normalised design.

        Args:
            design: Array
                Normalised designs, shape (..., design_dim).

        Returns:
            Array
                Measurement locations, shape (..., design_dim).
        """
        return self.likelihood.physical_design(design)

    def mean(self, theta: Array, design: Array) -> Array:
        """Noise-free observation mean, the assumed mean log intensity plus the bias.

        Args:
            theta: Array
                Flattened source coordinates, shape (param_dim,).
            design: Array
                Normalised design, shape (design_dim,).

        Returns:
            Array
                Biased mean log intensity, a scalar.
        """
        return self.likelihood.mean(theta, design) + self.observation_bias

    def _dist(self, theta: Array, obs: Array, design: Array):
        """Observation distribution, centred at the biased mean."""
        return distrax.Normal(loc=self.mean(theta, design), scale=self.noise_scale)

    def init(self, rng_key: Array) -> Array:
        """Initial observation of the wrapped likelihood.

        Args:
            rng_key: Array
                Random key.

        Returns:
            Array
                Initial observation.
        """
        return self.likelihood.init(rng_key)

    @partial(jnp.vectorize, signature="(k),(p),(o),(d)->(o)", excluded={0})
    def sample(self, rng_key: Array, theta: Array, obs: Array, design: Array) -> Array:
        """Sample the next observation.

        Args:
            rng_key: Array
                Random key.
            theta: Array
                Source coordinates.
            obs: Array
                Current observation.
            design: Array
                Design.

        Returns:
            Array
                Next observation.
        """
        return jnp.atleast_1d(self._dist(theta, obs, design).sample(seed=rng_key))

    @partial(jnp.vectorize, signature="(o),(p),(o),(d)->()", excluded={0})
    def log_prob(self, next_obs: Array, theta: Array, obs: Array, design: Array) -> Array:
        """Log density of the next observation.

        Args:
            next_obs: Array
                Next observation.
            theta: Array
                Source coordinates.
            obs: Array
                Current observation.
            design: Array
                Design.

        Returns:
            Array
                Log density.
        """
        return self._dist(theta, obs, design).log_prob(next_obs[0])


def create_location_likelihood(
    *,
    exponent: float = 2.0,
    noise_scale: float = 0.5,
    smoothing: float = 1e-4,
    observation_bias: float = 0.0,
) -> LocationLikelihood | BiasedLocationLikelihood:
    """Build the assumed likelihood, or its calibration-biased truth when ``observation_bias != 0``.

    Args:
        exponent: float
            Power applied to the source distance.
        noise_scale: float
            Observation noise standard deviation.
        smoothing: float
            Constant added to the distance power.
        observation_bias: float
            Fixed offset on the mean log intensity.

    Returns:
        LocationLikelihood | BiasedLocationLikelihood
            The plain likelihood for zero bias, otherwise its biased wrapper.
    """
    for name, value in (("exponent", exponent), ("noise_scale", noise_scale), ("smoothing", smoothing)):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if not math.isfinite(observation_bias):
        raise ValueError("observation_bias must be finite")
    likelihood = LocationLikelihood(exponent=exponent, noise_scale=noise_scale, smoothing=smoothing)
    if observation_bias != 0:
        return BiasedLocationLikelihood(likelihood, observation_bias)
    return likelihood
