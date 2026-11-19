"""Optional likelihood misspecification for the source-finding model.

The contamination component changes only the observation-noise distribution.
Both components are centered at the existing log intensity, and the component
indicator is independently redrawn and marginalized at every measurement.
Radial heteroscedasticity instead lets Gaussian noise increase with the
physical sensor distance from the origin. The scientific parameter remains
the four coordinates of the two sources. A fixed observation bias models
multiplicative instrument calibration while retaining the original field.
Known source amplitudes can instead change the two source contributions while
preserving the background, distance law, noise, and four-coordinate target.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial

import distrax
import jax.numpy as jnp
from jax import Array

from robayesed.envs.models.location import LocationLikelihood


class _LocationNoiseWrapper:
    """Shared unchanged field, dimensions, and vectorized likelihood protocol."""

    likelihood: LocationLikelihood

    def _dist(self, theta: Array, obs: Array, design: Array):
        """Construct the observation distribution supplied by a concrete wrapper."""
        raise NotImplementedError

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

    def init(self, rng_key: Array) -> Array:
        return self.likelihood.init(rng_key)

    @partial(jnp.vectorize, signature="(k),(p),(o),(d)->(o)", excluded={0})
    def sample(self, rng_key: Array, theta: Array, obs: Array, design: Array) -> Array:
        return jnp.atleast_1d(self._dist(theta, obs, design).sample(seed=rng_key))

    @partial(jnp.vectorize, signature="(o),(p),(o),(d)->()", excluded={0})
    def log_prob(self, next_obs: Array, theta: Array, obs: Array, design: Array) -> Array:
        return self._dist(theta, obs, design).log_prob(next_obs[0])


@dataclass(frozen=True)
class ContaminatedLocationLikelihood(_LocationNoiseWrapper):
    """A fixed centered two-Gaussian mixture around the original log intensity.

    ``outlier_scale`` is the outlier component's absolute standard deviation,
    not a multiplier of the base noise scale. The default is therefore
    ``(1-p) Normal(log I, 0.5) + p Normal(log I, 2.0)``.
    """

    likelihood: LocationLikelihood
    contamination_prob: float = 0.1
    outlier_scale: float = 2.0

    def __post_init__(self):
        if not math.isfinite(self.contamination_prob) or not 0 <= self.contamination_prob <= 1:
            raise ValueError("contamination_prob must be finite and in [0, 1]")
        if not math.isfinite(self.outlier_scale) or self.outlier_scale <= 0:
            raise ValueError("outlier_scale must be finite and positive")

    def _dist(self, theta: Array, obs: Array, design: Array):
        # Preserve the existing distribution and key semantics at p=0, even
        # when callers instantiate this wrapper directly rather than factory.
        if self.contamination_prob == 0:
            return self.likelihood._dist(theta, obs, design)
        log_intensity = jnp.log(self._intensity(theta, design))
        return distrax.MixtureSameFamily(
            mixture_distribution=distrax.Categorical(
                probs=jnp.asarray([1 - self.contamination_prob, self.contamination_prob])
            ),
            components_distribution=distrax.Normal(
                loc=jnp.repeat(log_intensity[None], 2, axis=0),
                scale=jnp.asarray([self.noise_scale, self.outlier_scale]),
            ),
        )


@dataclass(frozen=True)
class RadialNoiseLocationLikelihood(_LocationNoiseWrapper):
    """Gaussian noise with variance ``sigma0² + tau² ||4*design||²``.

    Noise depends only on the chosen physical sensor position, never on the
    source parameters. Both Gaussian mean and target remain unchanged.
    """

    likelihood: LocationLikelihood
    radial_noise_scale: float = 1.0

    def __post_init__(self):
        if not math.isfinite(self.radial_noise_scale) or self.radial_noise_scale < 0:
            raise ValueError("radial_noise_scale must be finite and nonnegative")

    def _dist(self, theta: Array, obs: Array, design: Array):
        if self.radial_noise_scale == 0:
            return self.likelihood._dist(theta, obs, design)
        physical_design = self._bijector().forward(design)
        scale = jnp.sqrt(self.noise_scale**2 + self.radial_noise_scale**2 * jnp.sum(physical_design**2))
        return distrax.Normal(loc=jnp.log(self._intensity(theta, design)), scale=scale)


@dataclass(frozen=True)
class BiasedLocationLikelihood(_LocationNoiseWrapper):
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

    def _dist(self, theta: Array, obs: Array, design: Array):
        if self.observation_bias == 0:
            return self.likelihood._dist(theta, obs, design)
        return distrax.Normal(
            loc=jnp.log(self._intensity(theta, design)) + self.observation_bias,
            scale=self.noise_scale,
        )


def validate_source_amplitudes(values: Sequence[float]) -> tuple[float, float]:
    """Return two finite positive amplitudes as a hashable fixed setting."""
    try:
        raw_values = tuple(values)
        if isinstance(values, (str, bytes)) or any(getattr(value, "ndim", 0) != 0 for value in raw_values):
            raise ValueError("expected scalar amplitudes")
        amplitudes = tuple(float(value) for value in raw_values)
    except (TypeError, ValueError) as exc:
        raise ValueError("source_amplitudes must contain exactly two finite positive values") from exc
    if len(amplitudes) != 2 or any(not math.isfinite(value) or value <= 0 for value in amplitudes):
        raise ValueError("source_amplitudes must contain exactly two finite positive values")
    return amplitudes


@dataclass(frozen=True)
class SourceAmplitudeLocationLikelihood(_LocationNoiseWrapper):
    """Known amplitudes attached to the first and second source coordinates.

    The field is ``base + sum(a_j / (m + ||theta_j - 4*design||**exponent))``.
    Unequal amplitudes distinguish the two source labels; amplitudes are fixed
    likelihood settings, never additional inferred parameters.
    """

    likelihood: LocationLikelihood
    source_amplitudes: tuple[float, float] = (1.0, 1.0)

    def __post_init__(self):
        object.__setattr__(self, "source_amplitudes", validate_source_amplitudes(self.source_amplitudes))

    def _intensity(self, theta: Array, design: Array) -> Array:
        if self.source_amplitudes == (self.likelihood.amplitude, self.likelihood.amplitude):
            return self.likelihood._intensity(theta, design)
        physical_design = self._bijector().forward(design)
        sources = theta.reshape(self.num_sources, self.design_dim)
        squared_distance = jnp.sum((sources - physical_design) ** 2, axis=-1)
        # Match the original likelihood: exponent applies to Euclidean
        # distance, equivalently exponent/2 applied to squared distance.
        distance_power = squared_distance ** (self.exponent / 2.0)
        return self.base + jnp.sum(jnp.asarray(self.source_amplitudes) / (self.smoothing + distance_power))

    def _dist(self, theta: Array, obs: Array, design: Array):
        if self.source_amplitudes == (self.likelihood.amplitude, self.likelihood.amplitude):
            return self.likelihood._dist(theta, obs, design)
        return distrax.Normal(loc=jnp.log(self._intensity(theta, design)), scale=self.noise_scale)


def create_location_likelihood(
    *,
    exponent: float = 2.0,
    noise_scale: float = 0.5,
    smoothing: float = 1e-4,
    contamination_prob: float = 0.0,
    outlier_scale: float = 2.0,
    radial_noise_scale: float = 0.0,
    observation_bias: float = 0.0,
    source_amplitudes: Sequence[float] = (1.0, 1.0),
) -> (
    LocationLikelihood
    | ContaminatedLocationLikelihood
    | RadialNoiseLocationLikelihood
    | BiasedLocationLikelihood
    | SourceAmplitudeLocationLikelihood
):
    """Build a likelihood, retaining exact legacy behavior at default settings.

    Nondefault source amplitudes, contamination, radial noise, and calibration
    bias cannot be combined: these experiments vary one new mechanism at a time.
    """
    for name, value in (
        ("exponent", exponent),
        ("noise_scale", noise_scale),
        ("smoothing", smoothing),
        ("outlier_scale", outlier_scale),
    ):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if not math.isfinite(contamination_prob) or not 0 <= contamination_prob <= 1:
        raise ValueError("contamination_prob must be finite and in [0, 1]")
    if not math.isfinite(radial_noise_scale) or radial_noise_scale < 0:
        raise ValueError("radial_noise_scale must be finite and nonnegative")
    if not math.isfinite(observation_bias):
        raise ValueError("observation_bias must be finite")
    if radial_noise_scale > 0 and contamination_prob > 0:
        raise ValueError("nonzero radial_noise_scale and contamination_prob cannot be combined")
    if observation_bias != 0 and (radial_noise_scale > 0 or contamination_prob > 0):
        raise ValueError("nonzero observation_bias cannot be combined with radial_noise_scale or contamination_prob")
    amplitudes = validate_source_amplitudes(source_amplitudes)
    if amplitudes != (1.0, 1.0) and (observation_bias != 0 or radial_noise_scale > 0 or contamination_prob > 0):
        raise ValueError("nondefault source_amplitudes cannot be combined with bias, radial noise, or contamination")
    likelihood = LocationLikelihood(exponent=exponent, noise_scale=noise_scale, smoothing=smoothing)
    if amplitudes != (1.0, 1.0):
        return SourceAmplitudeLocationLikelihood(likelihood, amplitudes)
    if observation_bias != 0:
        return BiasedLocationLikelihood(likelihood, observation_bias)
    if radial_noise_scale > 0:
        return RadialNoiseLocationLikelihood(likelihood, radial_noise_scale)
    if contamination_prob == 0:
        return likelihood
    return ContaminatedLocationLikelihood(likelihood, contamination_prob, outlier_scale)
