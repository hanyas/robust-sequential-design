"""Cloud-conditioned random-walk step proposals.

Symmetric proposals consumed by the random-walk MH kernels in
``rsed.inference.rwmh`` as their ``proposal_fn``: given the current
particle cloud they return a proposed cloud, adapting the step
covariance to the cloud itself. They carry no learnable parameters --
the handcrafted counterpart to the amortized ``HistoryProposal`` models.
"""

from __future__ import annotations

from typing import Callable

from jax import Array
from jax import random
import jax.numpy as jnp


def make_cov_proposal(scale: float = 1.0) -> Callable:
    """Random-walk proposal preconditioned on the cloud covariance.

    Computes the weighted empirical covariance of the given particles
    and proposes ``particles + scale * eps @ sqrt(cov).T``. Symmetric,
    so no Hastings correction is needed.

    Args:
        scale: float
            Multiplier on the covariance square root.

    Returns:
        Callable
            ``proposal(rng_key, particles, weights) -> proposals``.
    """

    def proposal(rng_key: Array, particles: Array, weights: Array) -> Array:
        mu = jnp.einsum("n,nd->d", weights, particles)
        divisor = jnp.sum(weights) - jnp.sum(weights**2) / jnp.sum(weights)
        covar = jnp.einsum("n,ni,nj->ij", weights, particles - mu, particles - mu) / divisor

        eig_vals, eig_vecs = jnp.linalg.eigh(covar)
        sqrt_eig_vals = jnp.sqrt(jnp.maximum(eig_vals, 1e-8))
        sqrt_covar = eig_vecs * sqrt_eig_vals

        eps = random.normal(rng_key, particles.shape)
        return particles + scale * eps @ sqrt_covar.T

    return proposal


def make_iso_proposal(scale: float = 0.1) -> Callable:
    """Isotropic Gaussian random-walk proposal factory.

    Args:
        scale: float
            Standard deviation of the proposal noise.

    Returns:
        Callable
            ``proposal(rng_key, particles, weights) -> proposals``;
            ``weights`` is accepted for interface parity and ignored.
    """

    def proposal(rng_key: Array, particles: Array, _weights: Array) -> Array:
        return particles + scale * random.normal(rng_key, particles.shape)

    return proposal
