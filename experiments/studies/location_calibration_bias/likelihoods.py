"""Calibration-bias misspecification for the source-finding model.

A fixed observation bias models multiplicative instrument calibration while
retaining the original field. The scientific parameter remains the four
coordinates of the two sources.
"""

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
    """Fixed calibration ``y ~ Normal(log I(theta, 4*design) + b, sigma)``.

    ``b`` is fixed and not inferred. It represents a multiplicative factor
    ``exp(b)`` on instrument intensity readings, without changing the source
    field or adding a coordinate to the inferential target.
    """

    likelihood: LocationLikelihood
    observation_bias: float = 0.0

    def __post_init__(self):
        if not math.isfinite(self.observation_bias):
            raise ValueError("observation_bias must be finite")

    @property
    def obs_dim(self):
        return self.likelihood.obs_dim

    @property
    def param_dim(self):
        return self.likelihood.param_dim

    @property
    def design_dim(self):
        return self.likelihood.design_dim

    @property
    def num_sources(self):
        return self.likelihood.num_sources

    @property
    def base(self):
        return self.likelihood.base

    @property
    def amplitude(self):
        return self.likelihood.amplitude

    @property
    def smoothing(self):
        return self.likelihood.smoothing

    @property
    def noise_scale(self):
        return self.likelihood.noise_scale

    @property
    def exponent(self):
        return self.likelihood.exponent

    def _bijector(self):
        return self.likelihood._bijector()

    def _intensity(self, theta: Array, design: Array) -> Array:
        return self.likelihood._intensity(theta, design)

    def _dist(self, theta: Array, obs: Array, design: Array):
        if self.observation_bias == 0:
            return self.likelihood._dist(theta, obs, design)
        return distrax.Normal(
            loc=jnp.log(self._intensity(theta, design)) + self.observation_bias,
            scale=self.noise_scale,
        )

    def init(self, rng_key: Array) -> Array:
        return self.likelihood.init(rng_key)

    @partial(jnp.vectorize, signature="(k),(p),(o),(d)->(o)", excluded={0})
    def sample(self, rng_key: Array, theta: Array, obs: Array, design: Array) -> Array:
        return jnp.atleast_1d(self._dist(theta, obs, design).sample(seed=rng_key))

    @partial(jnp.vectorize, signature="(o),(p),(o),(d)->()", excluded={0})
    def log_prob(self, next_obs: Array, theta: Array, obs: Array, design: Array) -> Array:
        return self._dist(theta, obs, design).log_prob(next_obs[0])


def create_location_likelihood(
    *,
    exponent: float = 2.0,
    noise_scale: float = 0.5,
    smoothing: float = 1e-4,
    observation_bias: float = 0.0,
) -> LocationLikelihood | BiasedLocationLikelihood:
    """Build the assumed likelihood, or its calibration-biased truth when ``observation_bias != 0``."""
    for name, value in (("exponent", exponent), ("noise_scale", noise_scale), ("smoothing", smoothing)):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if not math.isfinite(observation_bias):
        raise ValueError("observation_bias must be finite")
    likelihood = LocationLikelihood(exponent=exponent, noise_scale=noise_scale, smoothing=smoothing)
    if observation_bias != 0:
        return BiasedLocationLikelihood(likelihood, observation_bias)
    return likelihood
