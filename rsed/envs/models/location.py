"""Location-finding generative model (Foster et al.) with bounded design transform."""

from __future__ import annotations

from functools import partial
from typing import Callable, NamedTuple

import distrax
from distrax import Block
from distrax import ScalarAffine
from jax import Array
import jax.numpy as jnp

from rsed.envs.models.pendulum import GaussianPrior
from rsed.inference.weights import systematic_resampling
from rsed.inference.types import Kernel

_DESIGN_SHIFT = 0.0
_DESIGN_SCALE = 4.0
_OBSERVATION_LOW = -3.0
# _OBSERVATION_LOW = -10.0
_OBSERVATION_HIGH = 10.0


class LocationLikelihood(NamedTuple):
    r"""Foster-style location-finding likelihood.

    Each step the experimenter places a probe at $\xi \in [-c, c]^d$ and hears
    a noisy reading $y \sim \mathcal{N}(\log \mu(\xi, \theta), \sigma^2)$ where

    $\mu(\xi, \theta) = b + \sum_{i=1}^{k} a / (m + \|\theta_i - \xi\|^2)$

    with per-source amplitude $a$, background $b$, and smoothing $m$.

    is the aggregate intensity from $k$ unknown source locations
    $\theta = (\theta_1, \ldots, \theta_k) \in \mathbb{R}^{k \times d}$,
    flattened to a $(kd,)$ parameter vector for the BA-MDP plumbing.

    The previous-observation argument is ignored: observations are i.i.d.
    given $\theta$ and the design.
    """

    obs_dim: int = 1
    param_dim: int = 4
    design_dim: int = 2
    num_sources: int = 2
    base: float = 0.1
    amplitude: float = 1.0
    smoothing: float = 1e-4
    noise_scale: float = 0.5

    def _bijector(self):
        return Block(ScalarAffine(shift=_DESIGN_SHIFT, scale=_DESIGN_SCALE), ndims=1)

    def _intensity(self, theta: Array, design: Array) -> Array:
        u = self._bijector().forward(design)
        sources = theta.reshape(self.num_sources, self.design_dim)
        sq_dist = jnp.sum((sources - u) ** 2, axis=-1)
        return self.base + jnp.sum(self.amplitude / (self.smoothing + sq_dist))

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


def create_location_ssm(num_time_steps: int = 10):
    """Location-finding state-space model with the default Gaussian prior.

    Args:
        num_time_steps: int
            Episode horizon ``T``.

    Returns:
        SSM
            Likelihood, prior, and horizon bundled for inference-only use.
    """
    from rsed.envs.types import SSM

    return SSM(
        likelihood=LocationLikelihood(),
        prior=GaussianPrior(mean=_DEFAULT_PRIOR_MEAN, cov=_DEFAULT_PRIOR_COV),
        num_time_steps=num_time_steps,
    )


def create_location_bamdp(
    kernel: Kernel,
    num_time_steps: int = 10,
    num_particles: int = 128,
    ess_threshold: float = 0.75,
    resample_fn: Callable = systematic_resampling,
):
    """Location-finding BA-MDP with an SMC belief and robust info-gain reward.

    Args:
        kernel: Kernel
            Rejuvenation move kernel for the inner SMC belief.
        num_time_steps: int
            Episode horizon ``T``.
        num_particles: int
            Inner belief particles ``M``.
        ess_threshold: float
            ESS fraction triggering the inner resample-move step.
        resample_fn: Callable
            Resampling function for the belief particles.

    Returns:
        BAMDP
            Belief dynamics, robust info-gain reward, and horizon bundled
            for training.
    """
    from rsed.envs.dynamics import SMCBeliefDynamics
    from rsed.envs.rewards import robust_info_gain_reward
    from rsed.envs.types import BAMDP
    from rsed.envs.types import Normalizer

    likelihood = LocationLikelihood()
    prior = GaussianPrior(mean=_DEFAULT_PRIOR_MEAN, cov=_DEFAULT_PRIOR_COV)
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
        num_time_steps=num_time_steps,
        normalizer=normalizer,
    )
