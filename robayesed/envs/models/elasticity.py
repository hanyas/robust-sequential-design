"""Constant elasticity of substitution experiment from [Foster et al., 2019](https://arxiv.org/pdf/1903.05480)."""

from __future__ import annotations

import math
from functools import partial
from typing import Callable
from typing import NamedTuple

import distrax
import jax
import jax.numpy as jnp
from distrax import Block
from distrax import Lambda
from distrax import ScalarAffine
from distrax import Transformed
from jax import Array
from jax.scipy.special import log_ndtr

from robayesed.inference.types import Kernel
from robayesed.inference.weights import systematic_resampling

_DESIGN_SHIFT = 50.005
_DESIGN_SCALE = 49.995

_OBSERVATION_LOW = 0.0
_OBSERVATION_HIGH = 1.0


class ElasticityPrior(NamedTuple):
    r"""Prior over the CES latent variables $\theta = (\rho, \alpha, u)$."""

    rho_concentration: tuple[float, float] = (1.0, 1.0)
    alpha_concentration: Array = jnp.ones(3)
    u_log_loc: float = 1.0
    u_log_scale: float = 3.0

    def _rho_dist(self) -> Transformed:
        return Transformed(
            distribution=distrax.Beta(self.rho_concentration[0], self.rho_concentration[1]),
            bijector=ScalarAffine(shift=0.01, scale=0.99),
        )

    def _alpha_dist(self) -> distrax.Dirichlet:
        return distrax.Dirichlet(self.alpha_concentration)

    def _u_dist(self) -> Transformed:
        base = distrax.Normal(self.u_log_loc, self.u_log_scale)
        return Transformed(distribution=base, bijector=Lambda(jnp.exp))

    def sample(self, rng_key: Array, sample_shape: tuple[int, ...]) -> Array:
        rho_key, alpha_key, u_key = jax.random.split(rng_key, 3)
        rho = self._rho_dist().sample(seed=rho_key, sample_shape=sample_shape)
        # Beta draws and the affine transform can round onto a boundary in
        # float32. Keep sampled rho inside the open support used by log_prob;
        # an endpoint otherwise introduces -inf log-prior and NaN SMC weights.
        lower = jnp.asarray(0.01, dtype=rho.dtype)
        upper = jnp.asarray(1.0, dtype=rho.dtype)
        rho = jnp.clip(rho, jnp.nextafter(lower, upper), jnp.nextafter(upper, lower))
        alpha = self._alpha_dist().sample(seed=alpha_key, sample_shape=sample_shape)
        u = self._u_dist().sample(seed=u_key, sample_shape=sample_shape)
        return jnp.concatenate([rho[..., None], alpha, u[..., None]], axis=-1)

    def log_prob(self, theta: Array) -> Array:
        rho = theta[..., 0]
        alpha = theta[..., 1:4]
        u = theta[..., 4]
        # Distrax's Dirichlet density formula assumes simplex-valued inputs;
        # it does not check the sum constraint for arbitrary MH proposals.
        on_support = (
            jnp.all(jnp.isfinite(theta), axis=-1)
            & (rho > 0.01)
            & (rho < 1.0)
            & jnp.all(alpha > 0.0, axis=-1)
            & jnp.isclose(jnp.sum(alpha, axis=-1), 1.0, rtol=0.0, atol=5e-7)
            & (u > 0.0)
        )
        rho = jnp.where(on_support, rho, 0.5)
        alpha = jnp.where(on_support[..., None], alpha, 1.0 / 3.0)
        u = jnp.where(on_support, u, 1.0)
        log_prob = self._rho_dist().log_prob(rho) + self._alpha_dist().log_prob(alpha) + self._u_dist().log_prob(u)
        return jnp.where(on_support, log_prob, -jnp.inf)


def make_elasticity_proposal(scale: float = 1.0) -> Callable:
    """Use the existing Gaussian random walk in the four independent coordinates.

    The third utility weight is determined by the other two. Reconstructing it
    preserves the simplex plane; the prior rejects negative weights and values
    outside rho/u support. This is an affine coordinate map, so the proposal is
    symmetric and needs no extra Hastings correction.
    """
    from robayesed.proposal.custom import make_cov_proposal

    propose = make_cov_proposal(scale)

    def proposal(rng_key: Array, particles: Array, weights: Array) -> Array:
        free = propose(rng_key, particles[:, jnp.array([0, 1, 2, 4])], weights)
        third_weight = 1.0 - free[:, 1:3].sum(axis=-1, keepdims=True)
        return jnp.concatenate([free[:, :3], third_weight, free[:, 3:]], axis=-1)

    return proposal


class ElasticityLikelihood(NamedTuple):
    r"""Censored logistic-normal rating model for a pair of baskets."""

    obs_dim: int = 1
    param_dim: int = 5
    design_dim: int = 6
    tau: float = 0.005
    epsilon: float = 2.0**-22
    clamp_val: float = 1e-6

    @property
    def _logit_lower(self) -> float:
        """Logit of the lower censoring bound $\\epsilon$."""
        return math.log(self.epsilon) - math.log1p(-self.epsilon)

    @property
    def _logit_upper(self) -> float:
        """Logit of the upper censoring bound $1 - \\epsilon$."""
        return -self._logit_lower

    def _bijector(self):
        return Block(ScalarAffine(shift=_DESIGN_SHIFT, scale=_DESIGN_SCALE), ndims=1)

    def _eta_params(self, theta: Array, design: Array) -> tuple[Array, Array]:
        rho = theta[0]
        alpha = theta[1:4]
        u = theta[4]

        baskets = self._bijector().forward(design)
        x, x_prime = baskets[0:3], baskets[3:6]

        def utility(basket: Array) -> Array:
            base = jnp.maximum(basket, self.clamp_val)
            return jnp.sum(alpha * base**rho) ** (1.0 / rho)

        mu = (utility(x) - utility(x_prime)) * u
        diff_norm = jnp.linalg.norm(x - x_prime)
        sigma = (1.0 + diff_norm) * self.tau * u
        return mu, sigma

    def _log_prob(self, y: Array, theta: Array, design: Array) -> Array:
        mu, sigma = self._eta_params(theta, design)

        # Continuous branch: y = sigmoid(eta), so p(y) = N(logit(y); mu, sigma^2) / (y (1 - y)).
        # Clamp y before the logs; boundary ratings take the censoring branches below, but
        # feeding log(0) into the unused continuous branch would poison the gradients.
        y_safe = jnp.clip(y, self.epsilon, 1.0 - self.epsilon)
        log_y = jnp.log(y_safe)
        log1m_y = jnp.log1p(-y_safe)
        logit_y = log_y - log1m_y
        log_cont = distrax.Normal(mu, sigma).log_prob(logit_y) - log_y - log1m_y

        # A small sigma (small u) sends the standardised bounds to -inf, so floor them.
        z_min = -1e3
        # Lower mass P(sigmoid(eta) <= eps) = Phi((logit(eps) - mu) / sigma).
        log_lower = log_ndtr(jnp.maximum((self._logit_lower - mu) / sigma, z_min))
        # Upper mass P(sigmoid(eta) >= 1 - eps) = Phi((mu - logit(1 - eps)) / sigma).
        log_upper = log_ndtr(jnp.maximum((mu - self._logit_upper) / sigma, z_min))

        lower = y <= self.epsilon
        upper = y >= 1.0 - self.epsilon
        return jax.lax.select(lower, log_lower, jax.lax.select(upper, log_upper, log_cont))

    def init(self, rng_key: Array) -> Array:
        return jnp.zeros(1)

    @partial(jnp.vectorize, signature="(k),(p),(o),(d)->(o)", excluded={0})
    def sample(self, rng_key: Array, theta: Array, obs: Array, design: Array) -> Array:
        mu, sigma = self._eta_params(theta, design)
        eta = mu + sigma * jax.random.normal(rng_key)
        y = jax.nn.sigmoid(eta)
        return jnp.atleast_1d(jnp.clip(y, self.epsilon, 1.0 - self.epsilon))

    @partial(jnp.vectorize, signature="(o),(p),(o),(d)->()", excluded={0})
    def log_prob(self, next_obs: Array, theta: Array, obs: Array, design: Array) -> Array:
        return self._log_prob(next_obs[0], theta, design)


def create_elasticity_ssm():
    """CES state-space model with the default Beta/Dirichlet/log-normal prior.

    Returns:
        SSM
            Likelihood, prior, and observation normalizer bundled for
            inference-only use.
    """
    from robayesed.envs.types import SSM
    from robayesed.envs.types import Normalizer

    return SSM(
        likelihood=ElasticityLikelihood(),
        prior=ElasticityPrior(),
        normalizer=Normalizer(low=_OBSERVATION_LOW, high=_OBSERVATION_HIGH),
    )


def create_elasticity_bamdp(
    kernel: Kernel,
    num_particles: int = 128,
    ess_threshold: float = 0.75,
    resample_fn: Callable = systematic_resampling,
):
    """CES BA-MDP with an SMC belief and robust info-gain reward.

    Args:
        kernel: Kernel
            Rejuvenation move kernel for the inner SMC belief.
        num_particles: int
            Inner belief particles ``M``.
        ess_threshold: float
            ESS fraction triggering the inner resample-move step.
        resample_fn: Callable
            Resampling function for the belief particles.

    Returns:
        BAMDP
            Belief dynamics, robust info-gain reward, and observation
            normalizer bundled for training.
    """
    from robayesed.envs.factories import create_smc_bamdp

    return create_smc_bamdp(
        create_elasticity_ssm(),
        kernel=kernel,
        ess_threshold=ess_threshold,
        resample_fn=resample_fn,
        num_particles=num_particles,
    )
