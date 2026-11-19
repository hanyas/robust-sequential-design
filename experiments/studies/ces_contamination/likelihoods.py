"""CES ratings with continuous (assumed) or rounded extreme (true) responses."""

from functools import partial
from typing import NamedTuple

import distrax
import jax
import jax.numpy as jnp
from jax.scipy.special import log_ndtr

from robayesed.envs.models.elasticity import ElasticityLikelihood


class CESLikelihood(NamedTuple):
    """CES rating likelihood with continuous censored or rounded responses.

    Attributes:
        tau: float
            Logit noise scale of the base elasticity model.
        rating_num_levels: int
            Zero for continuous ratings, otherwise the number of rounded rating levels.
        epsilon: float
            Censoring margin at both rating bounds.
        obs_dim: int
            Observation dimension.
        param_dim: int
            Parameter dimension.
        design_dim: int
            Design dimension, a pair of three-good baskets.
    """

    tau: float = 0.005
    rating_num_levels: int = 0
    epsilon: float = 2.0**-22
    obs_dim: int = 1
    param_dim: int = 5
    design_dim: int = 6

    def _base(self):
        """Base elasticity likelihood with the same ``tau`` and ``epsilon``."""
        return ElasticityLikelihood(tau=self.tau, epsilon=self.epsilon)

    def physical_design(self, design):
        """Basket quantities of a normalised design.

        Args:
            design
                Normalised designs, shape (..., design_dim).

        Returns:
            Array
                Quantities of the two three-good baskets.
        """
        return self._base().physical_design(design)

    def logit_params(self, theta, design):
        """Logit-scale rating mean and standard deviation from the base model.

        Args:
            theta
                CES parameters.
            design
                Pair of baskets.

        Returns:
            tuple[Array, Array]
                Mean and standard deviation of the logit rating.
        """
        return self._base().logit_params(theta, design)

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
        # Preserve the base model's finite-tail convention for comparison.
        bound = self._base().logit_lower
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
                Pair of baskets.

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
                Pair of baskets.

        Returns:
            Array
                Log density, or log probability for rounded ratings.
        """
        mu, sigma = self.logit_params(theta, design)
        return self._rating_log_prob(next_obs[0], mu, sigma)
