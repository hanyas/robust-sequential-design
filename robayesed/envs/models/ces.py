"""Constant elasticity of substitution (CES) preference model from [Foster et al., 2019](https://arxiv.org/pdf/1903.05480)."""

from __future__ import annotations

import math
from functools import partial
from typing import Callable
from typing import NamedTuple

import distrax
import jax
import jax.numpy as jnp
from distrax import Lambda
from distrax import ScalarAffine
from distrax import Transformed
from jax import Array
from jax.scipy.special import log_ndtr

from robayesed.envs.designs import AffineDesignMap
from robayesed.envs.designs import map_designs
from robayesed.inference.types import Kernel
from robayesed.inference.weights import systematic_resampling

_OBSERVATION_LOW = 0.0
_OBSERVATION_HIGH = 1.0


class CESPrior(NamedTuple):
    """Prior over the CES parameters ``(rho, alpha_1, alpha_2, alpha_3, u)``.

    ``rho`` is Beta-distributed on ``(0.01, 1)``, the utility weights are Dirichlet, and ``u`` is log-normal.
    """

    rho_concentration: tuple[float, float] = (1.0, 1.0)
    alpha_concentration: Array = jnp.ones(3)
    u_log_loc: float = 1.0
    u_log_scale: float = 3.0

    def _rho_dist(self) -> Transformed:
        """Beta distribution shifted and scaled onto ``(0.01, 1)``."""
        return Transformed(
            distribution=distrax.Beta(self.rho_concentration[0], self.rho_concentration[1]),
            bijector=ScalarAffine(shift=0.01, scale=0.99),
        )

    def _alpha_dist(self) -> distrax.Dirichlet:
        """Dirichlet distribution over the utility weights."""
        return distrax.Dirichlet(self.alpha_concentration)

    def _u_dist(self) -> Transformed:
        """Log-normal distribution over the utility scale ``u``."""
        base = distrax.Normal(self.u_log_loc, self.u_log_scale)
        return Transformed(distribution=base, bijector=Lambda(jnp.exp))

    def sample(self, rng_key: Array, sample_shape: tuple[int, ...]) -> Array:
        """Draw parameters from the prior.

        Args:
            rng_key: Array
                Random key.
            sample_shape: tuple[int, ...]
                Leading shape of the draw.

        Returns:
            Array
                Parameters, shape (*sample_shape, 5), with ``rho`` strictly inside its support.
        """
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
        """Evaluate the prior log density.

        Args:
            theta: Array
                Parameters, shape (..., 5).

        Returns:
            Array
                Log density, shape (...); ``-inf`` off the support, including weights off the simplex.
        """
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


def make_ces_proposal(scale: float = 1.0) -> Callable:
    """Build a covariance-preconditioned random walk on the four free CES coordinates.

    The third utility weight is reconstructed from the other two, keeping proposals on the simplex plane.
    The map is affine, so the proposal stays symmetric.

    Args:
        scale: float
            Multiplier on the covariance square root.

    Returns:
        Callable
            ``proposal(rng_key, particles, weights) -> proposals``.
    """
    from robayesed.proposal.custom import make_cov_proposal

    propose = make_cov_proposal(scale)

    def proposal(rng_key: Array, particles: Array, weights: Array) -> Array:
        free = propose(rng_key, particles[:, jnp.array([0, 1, 2, 4])], weights)
        third_weight = 1.0 - free[:, 1:3].sum(axis=-1, keepdims=True)
        return jnp.concatenate([free[:, :3], third_weight, free[:, 3:]], axis=-1)

    return proposal


class CESLikelihood(NamedTuple):
    """Rating of a pair of three-good baskets by a noisy CES utility comparison.

    The latent logit rating is normal; the rating is its sigmoid, censored within ``epsilon`` of 0 and 1, or
    rounded to ``rating_num_levels`` evenly spaced levels when that is nonzero.

    Attributes:
        obs_dim: int
            Observation dimension.
        param_dim: int
            Parameter dimension, ``(rho, alpha_1, alpha_2, alpha_3, u)``.
        design_dim: int
            Design dimension, the quantities of two three-good baskets.
        tau: float
            Logit noise scale.
        rating_num_levels: int
            Zero for continuous ratings, otherwise the number of rounded rating levels.
        epsilon: float
            Censoring margin at both rating bounds.
        clamp_val: float
            Smallest basket quantity entering the utility.
    """

    obs_dim: int = 1
    param_dim: int = 5
    design_dim: int = 6
    tau: float = 0.005
    rating_num_levels: int = 0
    epsilon: float = 2.0**-22
    clamp_val: float = 1e-6

    @property
    def logit_lower(self) -> float:
        """Logit of the lower censoring bound ``epsilon``."""
        return math.log(self.epsilon) - math.log1p(-self.epsilon)

    @property
    def logit_upper(self) -> float:
        """Logit of the upper censoring bound ``1 - epsilon``."""
        return -self.logit_lower

    def logit_params(self, theta: Array, design: Array) -> tuple[Array, Array]:
        """Mean and standard deviation of the latent logit rating.

        Args:
            theta: Array
                Parameters ``(rho, alpha_1, alpha_2, alpha_3, u)``, shape (param_dim,).
            design: Array
                Quantities of the two three-good baskets, shape (design_dim,).

        Returns:
            tuple[Array, Array]
                Mean and standard deviation of the logit rating, scalars.
        """
        rho = theta[0]
        alpha = theta[1:4]
        u = theta[4]

        x, x_prime = design[0:3], design[3:6]

        def utility(basket: Array) -> Array:
            base = jnp.maximum(basket, self.clamp_val)
            return jnp.sum(alpha * base**rho) ** (1.0 / rho)

        mu = (utility(x) - utility(x_prime)) * u
        diff_norm = jnp.linalg.norm(x - x_prime)
        sigma = (1.0 + diff_norm) * self.tau * u
        return mu, sigma

    def _rounded_rating(self, y):
        """Representative value of the rounded rating level containing ``y``."""
        intervals = self.rating_num_levels - 1
        # A constant lookup table gives identical categorical representatives
        # under eager evaluation and XLA reciprocal/fusion transformations.
        grid = jnp.asarray([max(self.epsilon, min(i / intervals, 1 - self.epsilon))
                            for i in range(self.rating_num_levels)], dtype=jnp.asarray(y).dtype)
        index = jnp.clip(jnp.round(y * intervals), 0, intervals).astype(jnp.int32)
        return grid[index]

    def _rounded_log_prob(self, y, mu, sigma):
        """Log probability of a rounded rating; the extreme levels absorb both tails."""
        intervals = self.rating_num_levels - 1
        index = jnp.clip(jnp.round(y * intervals), 0, intervals)
        low = jnp.clip((index - .5) / intervals, self.epsilon, 1 - self.epsilon)
        high = jnp.clip((index + .5) / intervals, self.epsilon, 1 - self.epsilon)
        low_eta, high_eta = jnp.log(low) - jnp.log1p(-low), jnp.log(high) - jnp.log1p(-high)
        center = ((low_eta + high_eta) * .5 - mu) / sigma
        width = (high_eta - low_eta) / sigma
        # Use survival probabilities in the upper tail to avoid 1 - Phi(z).
        low_z, high_z = center - width * .5, center + width * .5
        big = log_ndtr(jnp.maximum(jnp.where(center <= 0, high_z, -low_z), -1e3))
        small = log_ndtr(jnp.maximum(jnp.where(center <= 0, low_z, -high_z), -1e3))
        ratio = jnp.minimum(small - big, -jnp.finfo(jnp.asarray(center).dtype).eps)
        interval = big + jnp.log(-jnp.expm1(ratio))
        # For very thin bins, standardized endpoints can round together in
        # float32. A midpoint expansion avoids subtracting those endpoints.
        thin = width * (1 + jnp.abs(center)) < 1e-3
        safe_center = jnp.where(thin, center, 0.)
        safe_width = jnp.where(thin, width, 1.)
        approximation = (-.5 * safe_center**2 - .5 * jnp.log(2 * jnp.pi) + jnp.log(safe_width)
                         + jnp.log1p((safe_center**2 - 1) * safe_width**2 / 24))
        interior = jnp.where(thin, approximation, interval)
        lower = log_ndtr(jnp.maximum((high_eta - mu) / sigma, -1e3))
        upper = log_ndtr(jnp.maximum((mu - low_eta) / sigma, -1e3))
        value = jnp.where(index == 0, lower, jnp.where(index == intervals, upper, interior))
        return jnp.where(y == self._rounded_rating(y), value, -jnp.inf)

    def _rating_log_prob(self, y, mu, sigma):
        """Rating log density, censored continuous or rounded categorical."""
        if self.rating_num_levels:
            return self._rounded_log_prob(y, mu, sigma)
        # Ratings beyond the censoring bounds carry the tail masses.
        bound = self.logit_lower
        y_safe = jnp.clip(y, self.epsilon, 1 - self.epsilon)
        log_y, log1m_y = jnp.log(y_safe), jnp.log1p(-y_safe)
        continuous = distrax.Normal(mu, sigma).log_prob(log_y - log1m_y) - log_y - log1m_y
        lower = log_ndtr(jnp.maximum((bound - mu) / sigma, -1e3))
        upper = log_ndtr(jnp.maximum((mu + bound) / sigma, -1e3))
        return jnp.where(y <= self.epsilon, lower, jnp.where(y >= 1 - self.epsilon, upper, continuous))

    def init(self, rng_key):
        """Initial observation, a zero rating.

        Args:
            rng_key
                Unused random key.

        Returns:
            Array
                Zero vector of shape (1,).
        """
        return jnp.zeros(1)

    @partial(jnp.vectorize, signature="(k),(p),(o),(d)->(o)", excluded={0})
    def sample(self, rng_key, theta, obs, design):
        """Sample a rating, rounded when ``rating_num_levels`` is nonzero.

        Args:
            rng_key
                Random key.
            theta
                CES parameters.
            obs
                Current observation.
            design
                Quantities of the two three-good baskets.

        Returns:
            Array
                Rating in [epsilon, 1 - epsilon].
        """
        # The three-way split keeps the observation noise of the saved campaigns.
        noise_key, _, _ = jax.random.split(rng_key, 3)
        mu, sigma = self.logit_params(theta, design)
        eta = mu + sigma * jax.random.normal(noise_key)
        y = jnp.clip(jax.nn.sigmoid(eta), self.epsilon, 1 - self.epsilon)
        if self.rating_num_levels:
            y = self._rounded_rating(y)
        return jnp.atleast_1d(y)

    @partial(jnp.vectorize, signature="(o),(p),(o),(d)->()", excluded={0})
    def log_prob(self, next_obs, theta, obs, design):
        """Log density of a rating.

        Args:
            next_obs
                Rating.
            theta
                CES parameters.
            obs
                Current observation.
            design
                Quantities of the two three-good baskets.

        Returns:
            Array
                Log density, or log probability for rounded ratings.
        """
        mu, sigma = self.logit_params(theta, design)
        return self._rating_log_prob(next_obs[0], mu, sigma)


def create_ces_ssm(
    tau: float = 0.005,
    rating_num_levels: int = 0,
    *,
    prior: CESPrior | None = None,
    design_bounds: tuple[float, float] = (0.01, 100.0),
):
    """CES state-space model with the default Beta/Dirichlet/log-normal prior.

    Args:
        tau: float
            Logit noise scale.
        rating_num_levels: int
            Zero for continuous ratings, otherwise the number of rounded rating levels.
        prior: CESPrior | None
            Parameter prior; ``None`` uses ``CESPrior()``.
        design_bounds: tuple[float, float]
            Basket quantities of the normalised designs -1 and 1.

    Returns:
        SSM
            Likelihood of normalised designs, prior, and observation normalizer.
    """
    from robayesed.envs.types import SSM
    from robayesed.envs.types import Normalizer

    if type(rating_num_levels) is not int or not (rating_num_levels == 0 or rating_num_levels >= 2):
        raise ValueError("rating_num_levels must be zero or an integer of at least two")
    return SSM(
        likelihood=map_designs(CESLikelihood(tau=tau, rating_num_levels=rating_num_levels), AffineDesignMap(*design_bounds)),
        prior=CESPrior() if prior is None else prior,
        normalizer=Normalizer(low=_OBSERVATION_LOW, high=_OBSERVATION_HIGH),
    )


def create_ces_bamdp(
    kernel: Kernel,
    num_particles: int = 128,
    ess_threshold: float = 0.75,
    resample_fn: Callable = systematic_resampling,
):
    """CES BA-MDP with continuous ratings, an SMC belief and robust info-gain reward.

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
        create_ces_ssm(),
        kernel=kernel,
        ess_threshold=ess_threshold,
        resample_fn=resample_fn,
        num_particles=num_particles,
    )
