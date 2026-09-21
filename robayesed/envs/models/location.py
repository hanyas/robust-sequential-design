"""Location-finding experiment from [Foster et al., 2019](https://arxiv.org/pdf/1903.05480)."""

from __future__ import annotations

import math
from functools import partial
from typing import Callable
from typing import NamedTuple

import distrax
import jax.numpy as jnp
from distrax import Block
from distrax import ScalarAffine
from jax import Array

from robayesed.envs.models.linear import GaussianPrior
from robayesed.inference.types import Kernel
from robayesed.inference.weights import systematic_resampling

_DESIGN_SHIFT = 0.0
_DESIGN_SCALE = 4.0
_OBSERVATION_LOW = -3.0
# _OBSERVATION_LOW = -10.0
_OBSERVATION_HIGH = 10.0


class LocationLikelihood(NamedTuple):
    r"""Foster-style location-finding likelihood."""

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
        return Block(ScalarAffine(shift=_DESIGN_SHIFT, scale=_DESIGN_SCALE), ndims=1)

    def _intensity(self, theta: Array, design: Array) -> Array:
        u = self._bijector().forward(design)
        sources = theta.reshape(self.num_sources, self.design_dim)
        sq_dist = jnp.sum((sources - u) ** 2, axis=-1)
        distance_power = sq_dist ** (self.exponent / 2.0)
        return self.base + jnp.sum(self.amplitude / (self.smoothing + distance_power))

    def _dist(self, theta: Array, obs: Array, design: Array) -> distrax.Normal:
        log_mu = jnp.log(self._intensity(theta, design))
        return distrax.Normal(loc=log_mu, scale=self.noise_scale)

    def init(self, rng_key: Array) -> Array:
        return jnp.zeros(1)

    @partial(jnp.vectorize, signature="(k),(p),(o),(d)->(o)", excluded={0})
    def sample(self, rng_key: Array, theta: Array, obs: Array, design: Array) -> Array:
        y = self._dist(theta, obs, design).sample(seed=rng_key)
        return jnp.atleast_1d(y)

    @partial(jnp.vectorize, signature="(o),(p),(o),(d)->()", excluded={0})
    def log_prob(self, next_obs: Array, theta: Array, obs: Array, design: Array) -> Array:
        return self._dist(theta, obs, design).log_prob(next_obs[0])


_DEFAULT_DIM = 2
_DEFAULT_NUM_SOURCES = 2
_DEFAULT_PARAM_DIM = _DEFAULT_NUM_SOURCES * _DEFAULT_DIM
_DEFAULT_PRIOR_MEAN = jnp.zeros(_DEFAULT_PARAM_DIM)
_DEFAULT_PRIOR_COV = jnp.eye(_DEFAULT_PARAM_DIM)


def create_location_ssm(exponent: float = 2.0, noise_scale: float = 0.5, *, smoothing: float = 1e-4, prior=None):
    """Location-finding state-space model with the default Gaussian prior.

    Args:
        exponent: Power applied to the Euclidean source distance in the
            likelihood. ``2.0`` reproduces the original task.
        noise_scale: Observation noise standard deviation in the likelihood.
        smoothing: Fixed source-field softening ``m``; not an inferred parameter.
        prior: Optional source-coordinate prior; defaults to the original
            four-dimensional standard Gaussian.

    Returns:
        SSM: Likelihood and prior bundled for inference-only use.
    """
    from robayesed.envs.types import SSM
    from robayesed.envs.types import Normalizer

    if not math.isfinite(smoothing) or smoothing <= 0:
        raise ValueError("smoothing must be finite and positive")
    return SSM(
        likelihood=LocationLikelihood(exponent=exponent, noise_scale=noise_scale, smoothing=smoothing),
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
    smoothing: float = 1e-4,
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
        exponent: Power applied to the Euclidean source distance in the
            likelihood. ``2.0`` reproduces the original task.
        noise_scale: Observation noise standard deviation in the likelihood.
        smoothing: Fixed source-field softening used by training simulation,
            belief updates, and rewards. Build a separate SSM for a true DGP.
        prior: Optional source-coordinate prior shared by training simulation
            and inference; defaults to the original standard Gaussian.

    Returns:
        BAMDP
            Belief dynamics and robust info-gain reward bundled
            for training.
    """
    from robayesed.envs.dynamics import SMCBeliefDynamics
    from robayesed.envs.rewards import robust_info_gain_reward
    from robayesed.envs.types import BAMDP
    from robayesed.envs.types import Normalizer

    if not math.isfinite(smoothing) or smoothing <= 0:
        raise ValueError("smoothing must be finite and positive")
    likelihood = LocationLikelihood(exponent=exponent, noise_scale=noise_scale, smoothing=smoothing)
    prior = GaussianPrior(mean=_DEFAULT_PRIOR_MEAN, cov=_DEFAULT_PRIOR_COV) if prior is None else prior
    dynamics = SMCBeliefDynamics(
        prior=prior,
        likelihood=likelihood,
        kernel=kernel,
        ess_threshold=ess_threshold,
        resample_fn=resample_fn,
        num_particles=num_particles,
    )
    reward_fn = robust_info_gain_reward(likelihood=likelihood)
    normalizer = Normalizer(low=_OBSERVATION_LOW, high=_OBSERVATION_HIGH)

    return BAMDP(
        dynamics=dynamics,
        reward_fn=reward_fn,
        normalizer=normalizer,
    )
