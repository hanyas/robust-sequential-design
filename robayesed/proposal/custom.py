"""Cloud-conditioned random-walk step proposals."""

from __future__ import annotations

from typing import Callable

import jax.numpy as jnp
from jax import Array
from jax import random


def make_cov_proposal(scale: float = 1.0) -> Callable:
    """Random-walk proposal preconditioned on the cloud covariance.

    Args:
        scale: float
            Multiplier on the covariance square root.

    Returns:
        Callable
            ``proposal(rng_key, particles, weights) -> proposals``.
    """

    def proposal(rng_key: Array, particles: Array, weights: Array) -> Array:
        from robayesed.inference.statistics import weighted_covariance

        covar = weighted_covariance(particles, weights)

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
