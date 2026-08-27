"""Hyperbolic temporal discounting, adapted from https://arxiv.org/abs/2103.02438."""

from __future__ import annotations

import math
from functools import partial
from typing import Callable, NamedTuple

import distrax
import jax
import jax.numpy as jnp
from jax import Array, random
from jax.scipy.special import ndtr

from robayesed.inference.types import Kernel
from robayesed.inference.weights import systematic_resampling

DELAYED_REWARD = 100.0
_D1_FLOOR = 1e-30


class HTDDesignBijector(distrax.Bijector):
    r"""Map raw designs to offers ``(D_1, R_0)`` in days and reward units.

    The transform is ``D_1 = exp(x_d - log_k_mean)`` and
    ``R_0 = 100 * sigmoid(x_r)``. Set ``log_k_mean = log E[k]`` to centre
    the delay near ``k D_1 = 1`` under the prior.

    The exponential is capped before evaluation to avoid overflow and NaN
    gradients. Log determinants describe the uncapped mathematical map;
    beyond the cap the implemented delay derivative is zero. The inverse
    floors zero delays and clips reward endpoints to give finite raw values.
    """

    def __init__(self, log_k_mean: float = 0.0):
        super().__init__(event_ndims_in=1)
        self.log_k_mean = log_k_mean

    def _log_delay(self, raw_design: Array) -> Array:
        max_exponent = math.log(jnp.finfo(raw_design.dtype).max) - 1.0
        return jnp.minimum(raw_design[..., 0] - self.log_k_mean, max_exponent)

    def forward(self, raw_design: Array) -> Array:
        delay = jnp.exp(self._log_delay(raw_design))
        reward = DELAYED_REWARD * jax.nn.sigmoid(raw_design[..., 1])
        return jnp.stack([delay, reward], axis=-1)

    def forward_log_det_jacobian(self, raw_design: Array) -> Array:
        reward_raw = raw_design[..., 1]
        return (
            raw_design[..., 0]
            - self.log_k_mean
            + math.log(DELAYED_REWARD)
            + jax.nn.log_sigmoid(reward_raw)
            + jax.nn.log_sigmoid(-reward_raw)
        )

    def forward_and_log_det(self, raw_design: Array) -> tuple[Array, Array]:
        return self.forward(raw_design), self.forward_log_det_jacobian(raw_design)

    def inverse(self, design: Array) -> Array:
        delay_raw = jnp.log(jnp.maximum(design[..., 0], _D1_FLOOR)) + self.log_k_mean
        fraction = jnp.clip(design[..., 1] / DELAYED_REWARD, 1e-6, 1.0 - 1e-6)
        reward_raw = jnp.log(fraction) - jnp.log1p(-fraction)
        return jnp.stack([delay_raw, reward_raw], axis=-1)

    def inverse_and_log_det(self, design: Array) -> tuple[Array, Array]:
        raw_design = self.inverse(design)
        return raw_design, -self.forward_log_det_jacobian(raw_design)


class HTDPrior(NamedTuple):
    r"""Independent prior over ``theta = (k, alpha)``.

    ``log k ~ Normal(k_loc, k_scale)`` and
    ``alpha ~ HalfNormal(alpha_scale)``. Both scales are standard deviations
    of the underlying normals, matching the supplied DAD reference code.
    Here ``alpha`` is choice noise, not the BA-MDP robustness parameter.
    """

    k_loc: float = -4.25
    k_scale: float = 1.5
    alpha_scale: float = 2.0

    @property
    def log_k_mean(self) -> float:
        """Logarithm of the prior mean discount rate, used to centre designs."""
        return self.k_loc + 0.5 * self.k_scale**2

    def sample(self, rng_key: Array, sample_shape: tuple[int, ...]) -> Array:
        k_key, alpha_key = random.split(rng_key)
        log_k = distrax.Normal(self.k_loc, self.k_scale).sample(
            seed=k_key, sample_shape=sample_shape
        )
        alpha = jnp.abs(
            distrax.Normal(0.0, self.alpha_scale).sample(
                seed=alpha_key, sample_shape=sample_shape
            )
        )
        return jnp.stack([jnp.exp(log_k), alpha], axis=-1)

    def log_prob(self, theta: Array) -> Array:
        k, alpha = theta[..., 0], theta[..., 1]
        # Keep the unused branch finite when a move kernel proposes k <= 0.
        log_k = jnp.log(jnp.where(k > 0.0, k, 1.0))
        logp_k = distrax.Normal(self.k_loc, self.k_scale).log_prob(log_k) - log_k
        logp_alpha = math.log(2.0) + distrax.Normal(0.0, self.alpha_scale).log_prob(
            alpha
        )
        return jnp.where((k > 0.0) & (alpha >= 0.0), logp_k + logp_alpha, -jnp.inf)


class HTDLikelihood(NamedTuple):
    r"""Binary choices between an immediate reward and a delayed reward of 100.

    Parameters are ``theta = (k, alpha)``. Designs are **raw** coordinates
    ``(x_d, x_r)`` transformed internally by :class:`HTDDesignBijector`.
    The delayed subjective value and probability of choosing it are

    .. math::
        V_1 = 100 / (1 + (k D_1)^s)^b, \qquad
        p(y=1) = \epsilon + (1 - 2\epsilon)\Phi((V_1 - R_0)/\alpha).

    ``exponent`` is the inner Rachlin exponent ``s``; ``outer_exponent`` is
    the outer Green-Myerson exponent ``b``. Both default to one. Observations
    have shape ``(..., 1)``; the previous observation is unused.

    A positive ``temperature`` enables differentiable relaxed sampling for
    standalone simulation. ``log_prob`` always evaluates a hard Bernoulli
    likelihood and returns ``-inf`` for nonbinary observations. Keep
    ``temperature=0`` when using SMC inference or BA-MDP training.
    """

    obs_dim: int = 1
    param_dim: int = 2
    design_dim: int = 2
    epsilon: float = 0.01
    exponent: float = 1.0
    outer_exponent: float = 1.0
    temperature: float = 0.0
    log_k_mean: float = HTDPrior().log_k_mean
    clamp_val: float = 1e-6

    def _bijector(self) -> HTDDesignBijector:
        return HTDDesignBijector(log_k_mean=self.log_k_mean)

    def make_prob(self, theta: Array, design: Array) -> Array:
        """Return delayed-choice probabilities, with shape ``(...)``.

        Both inputs have final dimension two and broadcast over leading
        dimensions, as in the other environment likelihoods.
        """
        k = theta[..., 0]
        alpha = jnp.maximum(theta[..., 1], self.clamp_val)
        transform = self._bijector()
        reward = DELAYED_REWARD * jax.nn.sigmoid(design[..., 1])

        # Evaluate the discount curve in log space: k * D_1 and its powers
        # can overflow even when the capped D_1 itself is finite. The safe
        # log also keeps rejected, out-of-support MCMC proposals evaluable.
        log_k = jnp.where(k > 0.0, jnp.log(jnp.where(k > 0.0, k, 1.0)), -jnp.inf)
        log_k_delay = log_k + transform._log_delay(design)
        log_discount = self.outer_exponent * jax.nn.softplus(
            self.exponent * log_k_delay
        )
        value = DELAYED_REWARD * jnp.exp(-log_discount)

        cdf_in = jnp.clip((value - reward) / alpha, -15.0, 15.0)
        prob = self.epsilon + (1.0 - 2.0 * self.epsilon) * ndtr(cdf_in)
        return jnp.clip(prob, self.clamp_val, 1.0 - self.clamp_val)

    def init(self, rng_key: Array) -> Array:
        return jnp.zeros(1)

    @partial(jnp.vectorize, signature="(k),(p),(o),(d)->(o)", excluded={0})
    def sample(self, rng_key: Array, theta: Array, obs: Array, design: Array) -> Array:
        prob = self.make_prob(theta, design)
        if self.temperature > 0.0:
            logits = jnp.log(prob) - jnp.log1p(-prob)
            y = jax.nn.sigmoid((logits + random.logistic(rng_key)) / self.temperature)
        else:
            # Float outcomes keep scan carries compatible with init().
            y = random.bernoulli(rng_key, prob).astype(prob.dtype)
        return jnp.atleast_1d(y)

    @partial(jnp.vectorize, signature="(o),(p),(o),(d)->()", excluded={0})
    def log_prob(
        self, next_obs: Array, theta: Array, obs: Array, design: Array
    ) -> Array:
        prob = self.make_prob(theta, design)
        y = next_obs[0]
        return jnp.where(
            y == 1.0, jnp.log(prob), jnp.where(y == 0.0, jnp.log1p(-prob), -jnp.inf)
        )


def create_htd_ssm(
    *,
    prior: HTDPrior | None = None,
    epsilon: float = 0.01,
    exponent: float = 1.0,
    outer_exponent: float = 1.0,
    log_k_mean: float | None = None,
):
    """HTD state-space model with a binary likelihood and observation normalizer.

    ``prior`` controls the discount-rate and choice-noise distributions.
    Unless overridden, the delay transform is centred using ``log E[k]``
    from this prior. ``epsilon``, ``exponent``, and ``outer_exponent`` are
    passed to :class:`HTDLikelihood`. Sampling is always hard Bernoulli.
    """
    from robayesed.envs.types import SSM, Normalizer

    if prior is None:
        prior = HTDPrior()
    if log_k_mean is None:
        log_k_mean = prior.log_k_mean
    return SSM(
        likelihood=HTDLikelihood(
            epsilon=epsilon,
            exponent=exponent,
            outer_exponent=outer_exponent,
            log_k_mean=log_k_mean,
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
    epsilon: float = 0.01,
    exponent: float = 1.0,
    outer_exponent: float = 1.0,
    log_k_mean: float | None = None,
):
    """HTD BA-MDP with SMC belief dynamics and a robust information-gain reward.

    The SMC arguments follow the other BA-MDP factories; the model arguments
    follow :func:`create_htd_ssm`. A log-space random-walk kernel is suitable
    for the positive parameters ``(k, alpha)``. Keep policy outputs in raw
    coordinates: the likelihood already transforms them into valid offers.
    """
    from robayesed.envs.dynamics import SMCBeliefDynamics
    from robayesed.envs.rewards import robust_info_gain_reward
    from robayesed.envs.types import BAMDP

    ssm = create_htd_ssm(
        prior=prior,
        epsilon=epsilon,
        exponent=exponent,
        outer_exponent=outer_exponent,
        log_k_mean=log_k_mean,
    )
    dynamics = SMCBeliefDynamics(
        prior=ssm.prior,
        likelihood=ssm.likelihood,
        kernel=kernel,
        ess_threshold=ess_threshold,
        resample_fn=resample_fn,
        num_particles=num_particles,
    )
    return BAMDP(
        dynamics=dynamics,
        reward_fn=robust_info_gain_reward(likelihood=ssm.likelihood),
        normalizer=ssm.normalizer,
    )
