"""CES ratings with response, precision, and design-execution misspecification.

Unrounded responses use censoring atoms and a continuous reference measure.
Rounded responses use categorical bin probabilities, including both tails.
"""

from functools import partial
from typing import NamedTuple

import distrax
import jax
import jax.numpy as jnp
from jax.scipy.special import log_ndtr

from robayesed.envs.models.elasticity import ElasticityLikelihood


class CESLikelihood(NamedTuple):
    tau: float = 0.005
    logit_bias: float = 0.0
    contamination_prob: float = 0.0
    outlier_logit_scale: float = 8.0
    logit_noise_floor: float = 0.0
    basket_quantization: float = 0.0
    rating_num_levels: int = 0
    epsilon: float = 2.0**-22
    obs_dim: int = 1
    param_dim: int = 5
    design_dim: int = 6

    def _base(self):
        return ElasticityLikelihood(tau=self.tau, epsilon=self.epsilon)

    def _eta_params(self, theta, design):
        if self.basket_quantization:
            bijector = self._base()._bijector()
            physical = bijector.forward(design)
            physical = jnp.clip(jnp.round(physical / self.basket_quantization) * self.basket_quantization,
                                0.01, 100.0)
            design = bijector.inverse(physical)
        mu, sigma = self._base()._eta_params(theta, design)
        if self.logit_noise_floor:
            sigma = jnp.sqrt(sigma**2 + self.logit_noise_floor**2)
        return mu + self.logit_bias, sigma

    def _rounded_rating(self, y):
        intervals = self.rating_num_levels - 1
        # A constant lookup table gives identical categorical representatives
        # under eager evaluation and XLA reciprocal/fusion transformations.
        grid = jnp.asarray([max(self.epsilon, min(i / intervals, 1 - self.epsilon))
                            for i in range(self.rating_num_levels)], dtype=jnp.asarray(y).dtype)
        index = jnp.clip(jnp.round(y * intervals), 0, intervals).astype(jnp.int32)
        return grid[index]

    def _rounded_log_prob(self, y, mu, sigma):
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
        if self.rating_num_levels:
            return self._rounded_log_prob(y, mu, sigma)
        # Preserve the base model's finite-tail convention for comparison.
        bound = self._base()._logit_lower
        y_safe = jnp.clip(y, self.epsilon, 1 - self.epsilon)
        log_y, log1m_y = jnp.log(y_safe), jnp.log1p(-y_safe)
        continuous = distrax.Normal(mu, sigma).log_prob(log_y - log1m_y) - log_y - log1m_y
        lower = log_ndtr(jnp.maximum((bound - mu) / sigma, -1e3))
        upper = log_ndtr(jnp.maximum((mu + bound) / sigma, -1e3))
        return jnp.where(y <= self.epsilon, lower, jnp.where(y >= 1 - self.epsilon, upper, continuous))

    def init(self, rng_key):
        return jnp.zeros(1)

    @partial(jnp.vectorize, signature="(k),(p),(o),(d)->(o)", excluded={0})
    def sample(self, rng_key, theta, obs, design):
        # Always split identically, preserving common random numbers across DGPs.
        noise_key, choice_key, outlier_key = jax.random.split(rng_key, 3)
        mu, sigma = self._eta_params(theta, design)
        eta = mu + sigma * jax.random.normal(noise_key)
        if self.contamination_prob:
            outlier = self.outlier_logit_scale * jax.random.normal(outlier_key)
            eta = jnp.where(jax.random.uniform(choice_key) < self.contamination_prob, outlier, eta)
        y = jnp.clip(jax.nn.sigmoid(eta), self.epsilon, 1 - self.epsilon)
        if self.rating_num_levels:
            y = self._rounded_rating(y)
        return jnp.atleast_1d(y)

    @partial(jnp.vectorize, signature="(o),(p),(o),(d)->()", excluded={0})
    def log_prob(self, next_obs, theta, obs, design):
        mu, sigma = self._eta_params(theta, design)
        regular = self._rating_log_prob(next_obs[0], mu, sigma)
        if not self.contamination_prob:
            return regular
        outlier = self._rating_log_prob(next_obs[0], 0.0, self.outlier_logit_scale)
        if self.contamination_prob == 1:
            return outlier
        return jnp.logaddexp(jnp.log1p(-self.contamination_prob) + regular,
                            jnp.log(self.contamination_prob) + outlier)
