"""Hyperbolic temporal discounting model following the DAD implementation of Foster et al. (2021)."""

from __future__ import annotations

import math
from functools import partial
from typing import Callable
from typing import NamedTuple

import distrax
import jax
import jax.numpy as jnp
from jax import Array
from jax import random
from jax.scipy.special import erf

from robayesed.envs.designs import map_designs
from robayesed.inference.types import Kernel
from robayesed.inference.weights import systematic_resampling

DELAYED_REWARD = 100.0
_CHOICE_NOISE_OFFSET = 1e-3
# Normalised designs in [-1, 1] map to the original DAD coordinates [-6, 6].
_DESIGN_SCALE = 6.0


class HTDPrior(NamedTuple):
    """Independent prior over positive ``theta = (k, eta)``.

    ``log k`` is normal with mean ``k_loc`` and standard deviation ``k_scale``; the choice noise ``eta`` is
    half-normal with scale ``choice_noise_scale``.
    """

    k_loc: float = -4.25
    k_scale: float = 1.5
    choice_noise_scale: float = 2.0

    @property
    def log_k_mean(self) -> float:
        """Logarithm of E[k], used to center the raw delay coordinate."""
        return self.k_loc + 0.5 * self.k_scale**2

    def sample(self, rng_key: Array, sample_shape: tuple[int, ...]) -> Array:
        """Draw parameters from the prior.

        Args:
            rng_key: Array
                Random key.
            sample_shape: tuple[int, ...]
                Leading shape of the draw.

        Returns:
            Array
                Parameters ``(k, eta)``, shape (*sample_shape, 2), both strictly positive.
        """
        k_key, eta_key = random.split(rng_key)
        log_k = distrax.Normal(self.k_loc, self.k_scale).sample(seed=k_key, sample_shape=sample_shape)
        eta = jnp.abs(distrax.Normal(0.0, self.choice_noise_scale).sample(seed=eta_key, sample_shape=sample_shape))
        # A floating-point normal draw can be exactly zero. Keep samples in
        # the open support required by log-space rejuvenation kernels.
        eta = jnp.maximum(eta, jnp.finfo(eta.dtype).tiny)
        return jnp.stack([jnp.exp(log_k), eta], axis=-1)

    def log_prob(self, theta: Array) -> Array:
        """Evaluate the prior log density.

        Args:
            theta: Array
                Parameters ``(k, eta)``, shape (..., 2).

        Returns:
            Array
                Log density, shape (...); ``-inf`` off the support.
        """
        k, eta = theta[..., 0], theta[..., 1]
        # Keep rejected, out-of-support proposals evaluable without log(0).
        log_k = jnp.log(jnp.where(k > 0.0, k, 1.0))
        logp_k = distrax.Normal(self.k_loc, self.k_scale).log_prob(log_k) - log_k
        logp_eta = math.log(2.0) + distrax.Normal(0.0, self.choice_noise_scale).log_prob(eta)
        return jnp.where((k > 0.0) & (eta >= 0.0), logp_k + logp_eta, -jnp.inf)


class HTDDesignMap(NamedTuple):
    """Map from normalised designs to ``(delay, immediate reward)``, following the DAD coordinates.

    Both coordinates scale by 6: the first into a log delay centred at ``-log_k_mean``, the second into the logit
    of the immediate reward's share of the delayed reward.

    Attributes:
        log_k_mean: float
            Log of the prior mean discount rate; keep it equal across models compared on the same designs.
    """

    log_k_mean: float

    def forward(self, design: Array) -> Array:
        """Delay and immediate reward of normalised designs.

        Args:
            design: Array
                Normalised designs, shape (..., 2).

        Returns:
            Array
                Delays and immediate rewards, shape (..., 2).
        """
        raw_design = _DESIGN_SCALE * design
        delay = jnp.exp(raw_design[..., 0] - self.log_k_mean)
        immediate_reward = DELAYED_REWARD * jax.nn.sigmoid(raw_design[..., 1])
        return jnp.stack([delay, immediate_reward], axis=-1)


class HTDLikelihood(NamedTuple):
    """Binary choice between an immediate reward now and a reward of 100 after a delay; ``y = 1`` is immediate.

    A design is ``(delay, immediate reward)``. ``inner_exponent`` and ``outer_exponent`` are fixed discount-curve
    powers; unit powers give hyperbolic discounting. ``lapse_prob`` is the fixed probability of a random choice on
    either side.
    """

    obs_dim: int = 1
    param_dim: int = 2
    design_dim: int = 2
    lapse_prob: float = 0.01
    inner_exponent: float = 1.0
    outer_exponent: float = 1.0

    def make_prob(self, theta: Array, design: Array) -> Array:
        """Immediate-choice probability, broadcasting over leading axes.

        Args:
            theta: Array
                Parameters ``(k, eta)``, shape (..., 2).
            design: Array
                Positive delay and immediate reward, shape (..., 2).

        Returns:
            Array
                Probability of choosing the immediate reward, shape (...).
        """
        k = theta[..., 0]
        eta = jnp.maximum(theta[..., 1], 0.0) + _CHOICE_NOISE_OFFSET
        # Safe for rejected proposals; valid k are strictly positive.
        log_k = jnp.where(k > 0.0, jnp.log(jnp.where(k > 0.0, k, 1.0)), -jnp.inf)
        log_k_delay = log_k + jnp.log(design[..., 0])
        # Avoid materializing kD or its powers, which can overflow.
        log_discount = self.outer_exponent * jax.nn.softplus(self.inner_exponent * log_k_delay)
        delayed_value = DELAYED_REWARD * jnp.exp(-log_discount)
        cdf = 0.5 + 0.5 * erf((design[..., 1] - delayed_value) / eta)
        return self.lapse_prob + (1.0 - 2.0 * self.lapse_prob) * cdf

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
                Delay and immediate reward, shape (..., design_dim).

        Returns:
            Array
                Next observation, shape (..., obs_dim), with values 0 or 1.
        """
        prob = self.make_prob(theta, design)
        # Float outcomes match the initial observation and replay/scan carries.
        return jnp.atleast_1d(random.bernoulli(rng_key, prob).astype(prob.dtype))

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
                Delay and immediate reward, shape (..., design_dim).

        Returns:
            Array
                Log density, shape (...); ``-inf`` for non-binary outcomes.
        """
        prob = self.make_prob(theta, design)
        y = next_obs[0]
        return jnp.where(y == 1.0, jnp.log(prob), jnp.where(y == 0.0, jnp.log1p(-prob), -jnp.inf))


def create_htd_ssm(
    *,
    prior: HTDPrior | None = None,
    lapse_prob: float = 0.01,
    log_k_mean: float | None = None,
    inner_exponent: float = 1.0,
    outer_exponent: float = 1.0,
):
    """HTD state-space model, centered at log E[k] unless overridden.

    Keep ``log_k_mean`` equal across models compared on the same designs so they describe the same offers.

    Args:
        prior: HTDPrior | None
            Parameter prior; ``None`` uses ``HTDPrior()``.
        lapse_prob: float
            Fixed symmetric lapse probability in [0, 0.5].
        log_k_mean: float | None
            Delay-centring offset of the design map; ``None`` uses the prior's ``log_k_mean``.
        inner_exponent: float
            Positive inner discount-curve power.
        outer_exponent: float
            Positive outer discount-curve power.

    Returns:
        SSM
            Likelihood of normalised designs, prior, and observation normalizer.
    """
    from robayesed.envs.types import SSM
    from robayesed.envs.types import Normalizer

    if not math.isfinite(lapse_prob) or not 0.0 <= lapse_prob <= 0.5:
        raise ValueError("lapse_prob must be finite and lie in [0, 0.5]")
    for name, value in (("inner_exponent", inner_exponent), ("outer_exponent", outer_exponent)):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive")
    if prior is None:
        prior = HTDPrior()
    if log_k_mean is None:
        log_k_mean = prior.log_k_mean
    return SSM(
        likelihood=map_designs(
            HTDLikelihood(lapse_prob=float(lapse_prob), inner_exponent=inner_exponent, outer_exponent=outer_exponent),
            HTDDesignMap(log_k_mean),
        ),
        prior=prior,
        normalizer=Normalizer(low=0.0, high=1.0),
    )


def create_htd_bamdp(
    kernel: Kernel,
    num_particles: int = 128,
    ess_threshold: float = 0.75,
    resample_fn: Callable = systematic_resampling,
    *,
    prior: HTDPrior | None = None,
    lapse_prob: float = 0.01,
    log_k_mean: float | None = None,
    inner_exponent: float = 1.0,
    outer_exponent: float = 1.0,
):
    """HTD BA-MDP with SMC beliefs and robust info-gain reward; unit discount-curve powers give the standard model.

    Args:
        kernel: Kernel
            Rejuvenation move kernel for the inner SMC belief.
        num_particles: int
            Inner belief particles ``M``.
        ess_threshold: float
            ESS fraction triggering the inner resample-move step.
        resample_fn: Callable
            Resampling function for the belief particles.
        prior: HTDPrior | None
            Parameter prior; ``None`` uses ``HTDPrior()``.
        lapse_prob: float
            Fixed symmetric lapse probability in [0, 0.5].
        log_k_mean: float | None
            Delay-centring offset; ``None`` uses the prior's ``log_k_mean``.
        inner_exponent: float
            Positive inner discount-curve power.
        outer_exponent: float
            Positive outer discount-curve power.

    Returns:
        BAMDP
            Belief dynamics, robust info-gain reward, and observation normalizer.
    """
    from robayesed.envs.factories import create_smc_bamdp

    ssm = create_htd_ssm(
        prior=prior,
        lapse_prob=lapse_prob,
        log_k_mean=log_k_mean,
        inner_exponent=inner_exponent,
        outer_exponent=outer_exponent,
    )
    return create_smc_bamdp(
        ssm,
        kernel=kernel,
        ess_threshold=ess_threshold,
        resample_fn=resample_fn,
        num_particles=num_particles,
    )
