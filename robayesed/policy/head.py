"""Shared policy heads: the Gaussian and uniform design distributions."""

from __future__ import annotations

import jax.numpy as jnp
from distrax import Bijector
from distrax import MultivariateNormalDiag
from distrax import Transformed
from flax import nnx
from jax import Array
from jax import random

from robayesed.policy.decoder import GaussDecoder


class GaussPolicyHead(nnx.Module):
    """Maps an encoder embedding to a Gaussian design distribution via a bijector."""

    def __init__(self, decoder: GaussDecoder, bijector: Bijector):
        """Store the Gaussian decoder and the output bijector.

        Args:
            decoder: GaussDecoder
                Maps the encoder embedding to (mean, log_std) of the base
                Gaussian.
            bijector: Bijector
                Invertible map applied to the base Gaussian (e.g. Tanh
                squash) to produce the sampling distribution.
        """
        self.decoder = decoder
        self.bijector = nnx.data(bijector)

    @property
    def dim(self) -> int:
        """Design dimensionality."""
        return self.decoder.dim

    def dist(self, hidden: Array) -> tuple[Transformed, Array]:
        """Build the bijector-transformed Gaussian at an embedding.

        Args:
            hidden: Array
                Encoder embedding, shape (..., input_dim).

        Returns:
            tuple[Transformed, Array]
                The transformed sampling distribution and the base-Gaussian
                mean, shape (..., design_dim).
        """
        mean, log_std = self.decoder(hidden)
        base = MultivariateNormalDiag(loc=mean, scale_diag=jnp.exp(log_std))
        return Transformed(distribution=base, bijector=self.bijector), mean

    def sample(self, rng_key: Array, hidden: Array) -> tuple[Array, Array]:
        """Sample a design and return the deterministic mean design.

        Args:
            rng_key: Array
                Random key for the sample.
            hidden: Array
                Encoder embedding, shape (..., input_dim).

        Returns:
            tuple[Array, Array]
                (sampled_design, deterministic_mean_design).
        """
        dist, mean = self.dist(hidden)
        return dist.sample(seed=rng_key), self.bijector.forward(mean)

    def log_prob(self, next_design: Array, hidden: Array) -> Array:
        """Score a design under the policy at an embedding.

        Args:
            next_design: Array
                Design to score, shape (..., design_dim).
            hidden: Array
                Encoder embedding, shape (..., input_dim).

        Returns:
            Array
                Log-probability of ``next_design``, shape (...,).
        """
        dist, _ = self.dist(hidden)
        return dist.log_prob(next_design)

    def sample_and_log_prob(self, rng_key: Array, hidden: Array) -> tuple[Array, Array, Array]:
        """Sample a design and return its log-prob and the mean design.

        Args:
            rng_key: Array
                Random key for the sample.
            hidden: Array
                Encoder embedding, shape (..., input_dim).

        Returns:
            tuple[Array, Array, Array]
                (sampled_design, log_prob, deterministic_mean_design).
        """
        dist, mean = self.dist(hidden)
        next_design, log_prob = dist.sample_and_log_prob(seed=rng_key)
        return next_design, log_prob, self.bijector.forward(mean)

    def mean(self, hidden: Array) -> Array:
        """Return the deterministic mean design at an embedding.

        Args:
            hidden: Array
                Encoder embedding, shape (..., input_dim).

        Returns:
            Array
                ``bijector(mean)``, shape (..., design_dim).
        """
        m, _ = self.decoder(hidden)
        return self.bijector.forward(m)

    def entropy(self) -> Array:
        """Return the entropy of the base Gaussian at a zero embedding.

        Returns:
            Array
                Scalar base entropy.
        """
        zero_hidden = jnp.zeros((self.decoder.input_dim,))
        _, log_std = self.decoder(zero_hidden)
        base = MultivariateNormalDiag(loc=jnp.zeros_like(log_std), scale_diag=jnp.exp(log_std))
        return base.entropy()


class UniformPolicyHead(nnx.Module):
    """Paramless uniform design distribution over ``[low, high]``."""

    def __init__(self, low: Array, high: Array):
        """Store the output range.

        Args:
            low: Array
                Lower bound, shape (design_dim,).
            high: Array
                Upper bound, shape (design_dim,).
        """
        self.low = nnx.data(jnp.asarray(low))
        self.high = nnx.data(jnp.asarray(high))
        self._dim = int(self.low.shape[-1])

    @property
    def dim(self) -> int:
        """Design dimensionality."""
        return self._dim

    def sample(self, rng_key: Array, batch_shape: tuple[int, ...] = ()) -> Array:
        """Draw an independent uniform design.

        Args:
            rng_key: Array
                Random key for the sample.
            batch_shape: tuple[int, ...]
                Leading shape of the drawn designs.

        Returns:
            Array
                Uniform design, shape ``(*batch_shape, design_dim)``.
        """
        return random.uniform(
            key=rng_key,
            shape=(*batch_shape, self._dim),
            minval=self.low,
            maxval=self.high,
        )
