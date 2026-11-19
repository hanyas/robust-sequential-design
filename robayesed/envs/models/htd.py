"""Hyperbolic temporal discounting from Foster et al. (2021).

Adapted from PR #4 and the original DAD implementation:
https://github.com/ae-foster/dad/blob/main/hyperbolic_temporal_discount.py
https://arxiv.org/abs/2103.02438

This follows the code's erf choice rule, delay centering, and 0.001 noise
offset, rather than the slightly different normal-CDF equation in the paper.
"""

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

from robayesed.inference.types import Kernel
from robayesed.inference.weights import systematic_resampling

DELAYED_REWARD = 100.0
_CHOICE_NOISE_OFFSET = 1e-3
# Normalized actions in [-1, 1] map to the original DAD coordinates [-6, 6].
_DESIGN_SCALE = 6.0


def _resolve_lapse_prob(epsilon: float | None, lapse_prob: float | None) -> float:
    """Resolve the legacy epsilon spelling without applying contamination twice."""
    if epsilon is not None and lapse_prob is not None and epsilon != lapse_prob:
        raise ValueError("epsilon and lapse_prob must agree when both are supplied")
    value = lapse_prob if lapse_prob is not None else (0.01 if epsilon is None else epsilon)
    if not math.isfinite(value) or not 0.0 <= value <= 0.5:
        raise ValueError("lapse_prob must be finite and lie in [0, 0.5]")
    return float(value)


class HTDPrior(NamedTuple):
    r"""Independent prior over positive ``theta = (k, eta)``.

    ``log k ~ Normal(k_loc, k_scale)`` and
    ``eta ~ HalfNormal(choice_noise_scale)``. Scales are the standard
    deviations of the underlying normals. Folding the DAD code's signed
    noise latent preserves its observation distribution while removing an
    unidentifiable sign. ``eta`` is distinct from the robustness ``alpha``.
    """

    k_loc: float = -4.25
    k_scale: float = 1.5
    choice_noise_scale: float = 2.0

    @property
    def log_k_mean(self) -> float:
        """Logarithm of E[k], used to center the raw delay coordinate."""
        return self.k_loc + 0.5 * self.k_scale**2

    def sample(self, rng_key: Array, sample_shape: tuple[int, ...]) -> Array:
        k_key, eta_key = random.split(rng_key)
        log_k = distrax.Normal(self.k_loc, self.k_scale).sample(seed=k_key, sample_shape=sample_shape)
        eta = jnp.abs(distrax.Normal(0.0, self.choice_noise_scale).sample(seed=eta_key, sample_shape=sample_shape))
        # A floating-point normal draw can be exactly zero. Keep samples in
        # the open support required by log-space rejuvenation kernels.
        eta = jnp.maximum(eta, jnp.finfo(eta.dtype).tiny)
        return jnp.stack([jnp.exp(log_k), eta], axis=-1)

    def log_prob(self, theta: Array) -> Array:
        k, eta = theta[..., 0], theta[..., 1]
        # Keep rejected, out-of-support proposals evaluable without log(0).
        log_k = jnp.log(jnp.where(k > 0.0, k, 1.0))
        logp_k = distrax.Normal(self.k_loc, self.k_scale).log_prob(log_k) - log_k
        logp_eta = math.log(2.0) + distrax.Normal(0.0, self.choice_noise_scale).log_prob(eta)
        return jnp.where((k > 0.0) & (eta >= 0.0), logp_k + logp_eta, -jnp.inf)


def transform_htd_design(design: Array, *, log_k_mean: float = HTDPrior().log_k_mean) -> Array:
    """Map normalized ``(..., 2)`` designs to ``(delay, immediate reward)``.

    Apply the DAD exp/sigmoid mapping to ``z = _DESIGN_SCALE * design``.
    The policy enforces ``[-1, 1]^2``; this helper does not clip. The
    likelihood computes discounted values directly in log space instead
    of materializing physical delays.
    """
    raw_design = _DESIGN_SCALE * design
    delay = jnp.exp(raw_design[..., 0] - log_k_mean)
    reward = DELAYED_REWARD * jax.nn.sigmoid(raw_design[..., 1])
    return jnp.stack([delay, reward], axis=-1)


class HTDLikelihood(NamedTuple):
    r"""Hard binary choices: ``y=1`` immediate, ``y=0`` delayed.

    Parameters are ``(k, eta)`` and designs are normalized to ``[-1, 1]^2``.
    The environment maps designs via ``z = _DESIGN_SCALE * design``.
    The delayed reward is 100, the immediate delay is zero, and

    .. math::
        V_D = 100 / [1 + (kD)^s]^b, \qquad
        P(y=1) = \epsilon + (1-2\epsilon)
        [1 + \operatorname{erf}((R - V_D)/(\eta+0.001))]/2.

    ``inner_exponent`` is ``s`` and ``outer_exponent`` is ``b``. Both must
    be finite and positive; both default to one for standard hyperbolic
    discounting. They are fixed model settings, not inferred parameters.
    Observations have shape ``(..., 1)``; the previous observation is unused.
    """

    obs_dim: int = 1
    param_dim: int = 2
    design_dim: int = 2
    epsilon: float = 0.01
    log_k_mean: float = HTDPrior().log_k_mean
    inner_exponent: float = 1.0
    outer_exponent: float = 1.0

    @property
    def lapse_prob(self) -> float:
        """Fixed symmetric lapse floor; epsilon retains its legacy tuple field.

        This is not a latent parameter or the total uniform-contamination
        probability. The inferred parameter vector remains (k, eta).
        """
        return self.epsilon

    def make_prob(self, theta: Array, design: Array) -> Array:
        """Immediate-choice probability, broadcasting over leading axes."""
        raw_design = _DESIGN_SCALE * design
        k = theta[..., 0]
        eta = jnp.maximum(theta[..., 1], 0.0) + _CHOICE_NOISE_OFFSET
        # Safe for rejected proposals; valid k are strictly positive.
        log_k = jnp.where(k > 0.0, jnp.log(jnp.where(k > 0.0, k, 1.0)), -jnp.inf)
        log_k_delay = log_k + raw_design[..., 0] - self.log_k_mean
        # Avoid materializing kD or its powers, which can overflow.
        log_discount = self.outer_exponent * jax.nn.softplus(self.inner_exponent * log_k_delay)
        delayed_value = DELAYED_REWARD * jnp.exp(-log_discount)
        immediate_value = DELAYED_REWARD * jax.nn.sigmoid(raw_design[..., 1])
        cdf = 0.5 + 0.5 * erf((immediate_value - delayed_value) / eta)
        return self.lapse_prob + (1.0 - 2.0 * self.lapse_prob) * cdf

    def init(self, rng_key: Array) -> Array:
        return jnp.zeros(1)

    @partial(jnp.vectorize, signature="(k),(p),(o),(d)->(o)", excluded={0})
    def sample(self, rng_key: Array, theta: Array, obs: Array, design: Array) -> Array:
        prob = self.make_prob(theta, design)
        # Float outcomes match the initial observation and replay/scan carries.
        return jnp.atleast_1d(random.bernoulli(rng_key, prob).astype(prob.dtype))

    @partial(jnp.vectorize, signature="(o),(p),(o),(d)->()", excluded={0})
    def log_prob(self, next_obs: Array, theta: Array, obs: Array, design: Array) -> Array:
        prob = self.make_prob(theta, design)
        y = next_obs[0]
        return jnp.where(y == 1.0, jnp.log(prob), jnp.where(y == 0.0, jnp.log1p(-prob), -jnp.inf))


def create_htd_ssm(
    *,
    prior: HTDPrior | None = None,
    epsilon: float | None = None,
    lapse_prob: float | None = None,
    log_k_mean: float | None = None,
    inner_exponent: float = 1.0,
    outer_exponent: float = 1.0,
):
    """HTD state-space model, centered at log E[k] unless overridden.

    ``lapse_prob`` is the fixed symmetric lapse floor, defaulting to 0.01;
    ``epsilon`` is its backwards-compatible alias. Supplying both requires
    equal values. Valid lapse floors lie in [0, 0.5]. The
    default prior learns both discount rate and choice noise. Designs are
    normalized to ``[-1, 1]^2``; the likelihood owns the physical mapping.

    Positive finite ``inner_exponent`` and ``outer_exponent`` set the fixed
    discount curve powers. For misspecification evaluation, use this SSM's
    likelihood to generate observations and a separate nominal likelihood
    for inference. Keep ``log_k_mean`` equal across both models so actions
    represent the same physical offers, even if their priors differ.
    """
    from robayesed.envs.types import SSM
    from robayesed.envs.types import Normalizer

    lapse_prob = _resolve_lapse_prob(epsilon, lapse_prob)
    for name, value in (("inner_exponent", inner_exponent), ("outer_exponent", outer_exponent)):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive")
    if prior is None:
        prior = HTDPrior()
    if log_k_mean is None:
        log_k_mean = prior.log_k_mean
    return SSM(
        likelihood=HTDLikelihood(
            epsilon=lapse_prob,
            log_k_mean=log_k_mean,
            inner_exponent=inner_exponent,
            outer_exponent=outer_exponent,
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
    epsilon: float | None = None,
    lapse_prob: float | None = None,
    log_k_mean: float | None = None,
):
    """Standard HTD BA-MDP with IBIS beliefs and robust info-gain reward.

    SMC arguments follow the other BA-MDP factories; model arguments follow
    :func:`create_htd_ssm`. A log-space random-walk kernel is suitable for
    positive ``(k, eta)``. Pass normalized designs in ``[-1, 1]^2``, not
    pre-transformed offers. Both discount curve powers are fixed at one;
    use :func:`create_htd_exponent_bamdp` to configure them.
    """
    return create_htd_exponent_bamdp(
        kernel=kernel,
        num_particles=num_particles,
        ess_threshold=ess_threshold,
        resample_fn=resample_fn,
        prior=prior,
        epsilon=epsilon,
        lapse_prob=lapse_prob,
        log_k_mean=log_k_mean,
    )


def create_htd_exponent_bamdp(
    kernel: Kernel,
    num_particles: int = 128,
    ess_threshold: float = 0.75,
    resample_fn: Callable = systematic_resampling,
    *,
    prior: HTDPrior | None = None,
    epsilon: float | None = None,
    lapse_prob: float | None = None,
    log_k_mean: float | None = None,
    inner_exponent: float = 1.0,
    outer_exponent: float = 1.0,
):
    """HTD BA-MDP with configurable inner and outer discount curve powers.

    Arguments follow :func:`create_htd_bamdp`, with positive finite powers
    as in :func:`create_htd_ssm`. Unit powers recover the standard model.
    The inferred parameters remain ``(k, eta)``.

    Simulation, belief updates, and rewards all use the configured powers.
    For later misspecification evaluation, sample observations from this
    model's ``dynamics.likelihood`` at a fixed theta per trajectory, while
    updating a separate nominal model's belief on those observations.
    """
    from robayesed.envs.factories import create_smc_bamdp

    ssm = create_htd_ssm(
        prior=prior,
        epsilon=epsilon,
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
