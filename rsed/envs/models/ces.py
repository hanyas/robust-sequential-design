r"""Constant elasticity of substitution experiment from [Foster et al., 2019](https://arxiv.org/pdf/1903.05480).

A participant compares two baskets of goods $x, x' \in [0, 100]^3$ and rates the
subjective difference in utility on a sliding scale in $[0, 1]$. The rating is a
censored sigmoid of a latent Gaussian $\eta$, so a large part of the design space
maps onto the boundary of the observation space. Observations are i.i.d. given the
latent parameters, so each comparison ignores the previous rating.

Convention: ``theta = (rho, alpha_1, alpha_2, alpha_3, u)`` and ``design = (x, x')``
flattened to six coordinates.
"""

from __future__ import annotations

import math
from functools import partial
from typing import Callable, NamedTuple

import distrax
import jax
import jax.numpy as jnp
from distrax import Block, Lambda, ScalarAffine, Transformed
from jax import Array
from jax.scipy.special import log_ndtr

from rsed.envs.dynamics import SMCBeliefDynamics
from rsed.envs.rewards import robust_info_gain_reward
from rsed.envs.types import BAMDP, SSM, Normalizer
from rsed.inference.weights import systematic_resampling
from rsed.types import Kernel

# Baskets live in [0, 100]^3; the policy emits designs in [-1, 1]^6 (tanh-squashed),
# so forward(d) = 50 * d + 50 maps each coordinate onto [0, 100].
_DESIGN_SHIFT = 50.0
_DESIGN_SCALE = 50.0

# Ratings are reported in [0, 1]; used by the BA-MDP observation normalizer.
_OBSERVATION_LOW = 0.0
_OBSERVATION_HIGH = 1.0


class CESPrior(NamedTuple):
    r"""Prior over the CES latent variables $\theta = (\rho, \alpha, u)$.

    The default prior factorises as

    $\rho \sim \mathrm{Beta}(1, 1), \quad
     \alpha \sim \mathrm{Dirichlet}(1, 1, 1), \quad
     \log u \sim \mathcal{N}(1, 3^2),$

    keeping $\rho \in (0, 1)$, $\alpha$ on the 2-simplex, and $u > 0$.
    """

    rho_concentration: tuple[float, float] = (1.0, 1.0)
    alpha_concentration: Array = jnp.ones(3)
    u_log_loc: float = 1.0
    u_log_scale: float = 3.0

    def _rho_dist(self) -> Transformed:
        return Transformed(
            distribution=distrax.Beta(
                self.rho_concentration[0], self.rho_concentration[1]
            ),
            bijector=ScalarAffine(shift=0.01, scale=0.99),
        )

    def _alpha_dist(self) -> distrax.Dirichlet:
        return distrax.Dirichlet(self.alpha_concentration)

    def _u_dist(self) -> Transformed:
        base = distrax.Normal(self.u_log_loc, self.u_log_scale)
        return Transformed(distribution=base, bijector=Lambda(jnp.exp))

    def log_prob(self, theta: Array) -> Array:
        rho = theta[..., 0]
        alpha = theta[..., 1:4]
        u = theta[..., 4]
        return (
            self._rho_dist().log_prob(rho)
            + self._alpha_dist().log_prob(alpha)
            + self._u_dist().log_prob(u)
        )

    def sample(self, rng_key: Array, sample_shape: tuple[int, ...]) -> Array:
        rho_key, alpha_key, u_key = jax.random.split(rng_key, 3)
        rho = self._rho_dist().sample(seed=rho_key, sample_shape=sample_shape)
        alpha = self._alpha_dist().sample(seed=alpha_key, sample_shape=sample_shape)
        u = self._u_dist().sample(seed=u_key, sample_shape=sample_shape)
        return jnp.concatenate([rho[..., None], alpha, u[..., None]], axis=-1)


class CESLikelihood(NamedTuple):
    r"""Censored logistic-normal rating model for a pair of baskets.

    Given latents $(\rho, \alpha, u)$ and a design $(x, x')$, the latent utility
    difference drives a Gaussian $\eta \sim \mathcal{N}(\mu, \sigma^2)$ with

    $\mu = u\,(U(x) - U(x')), \quad
     \sigma = \tau\,u\,(1 + \|x - x'\|), \quad
     U(z) = \big(\textstyle\sum_i \alpha_i z_i^{\rho}\big)^{1/\rho}.$

    The reported rating is $y = \mathrm{sigmoid}(\eta)$ censored to
    $[\epsilon, 1 - \epsilon]$, so boundary ratings carry the tail mass of $\eta$.

    Ratings are i.i.d. given the latents and the design, so the previous-observation
    argument is ignored.
    """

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

    def _outcome_log_prob(self, y: Array, theta: Array, design: Array) -> Array:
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
        return jnp.where(lower, log_lower, jnp.where(upper, log_upper, log_cont))

    def init(self, rng_key: Array) -> Array:
        return jnp.zeros(1)

    @partial(jnp.vectorize, signature="(k),(p),(o),(d)->(o)", excluded={0})
    def sample(self, rng_key: Array, theta: Array, obs: Array, design: Array) -> Array:
        mu, sigma = self._eta_params(theta, design)
        eta = mu + sigma * jax.random.normal(rng_key)
        y = jax.nn.sigmoid(eta)
        return jnp.atleast_1d(jnp.clip(y, self.epsilon, 1.0 - self.epsilon))

    @partial(jnp.vectorize, signature="(o),(p),(o),(d)->()", excluded={0})
    def log_prob(
        self, next_obs: Array, theta: Array, obs: Array, design: Array
    ) -> Array:
        return self._outcome_log_prob(next_obs[0], theta, design)


def create_ces_ssm(num_time_steps: int = 10):
    """CES state-space model with the default Beta/Dirichlet/log-normal prior.

    Args:
        num_time_steps: int
            Episode horizon ``T``.

    Returns:
        SSM
            Likelihood, prior, and horizon bundled for inference-only use.
    """
    return SSM(
        likelihood=CESLikelihood(),
        prior=CESPrior(),
        num_time_steps=num_time_steps,
    )


def create_ces_bamdp(
    kernel: Kernel,
    num_time_steps: int = 10,
    num_particles: int = 128,
    ess_threshold: float = 0.75,
    resample_fn: Callable = systematic_resampling,
):
    """CES BA-MDP with an SMC belief and robust info-gain reward.

    The latents are constrained (``rho`` on ``(0, 1)``, ``alpha`` on the simplex,
    ``u`` positive); pair with a rejuvenation kernel that respects those supports.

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
    likelihood = CESLikelihood()
    prior = CESPrior()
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
