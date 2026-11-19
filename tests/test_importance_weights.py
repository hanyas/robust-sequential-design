"""Importance weights must be invariant to a shared log-density offset."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from robayesed.inference.weights import effective_sample_size
from robayesed.inference.weights import normalize_log_weights


@pytest.mark.parametrize("offset", [-1e6, -1e8, -1e10, 1e10])
def test_equal_log_weights_preserve_unit_mass_and_particle_count(offset: float) -> None:
    values = jnp.full((2, 128), offset, dtype=jnp.float32)

    log_weights, weights = jax.jit(normalize_log_weights)(values)
    ess = jax.jit(effective_sample_size)(values)

    np.testing.assert_allclose(log_weights, -np.log(128), rtol=1e-6)
    np.testing.assert_allclose(weights, 1.0 / 128, rtol=1e-6)
    np.testing.assert_allclose(weights.sum(axis=-1), 1.0, rtol=1e-6)
    np.testing.assert_allclose(ess, 128, rtol=1e-6)


@pytest.mark.parametrize("offset", [-1e6, -1e8, 1e8])
def test_unequal_log_weights_are_invariant_to_representable_offsets(offset: float) -> None:
    relative = np.array([[-16.0, -8.0, 0.0], [0.0, -np.inf, -8.0]])
    expected = np.exp(relative)
    expected /= expected.sum(axis=-1, keepdims=True)
    values = jnp.asarray(relative, dtype=jnp.float32) + offset

    _, weights = jax.jit(normalize_log_weights)(values)
    ess = jax.jit(effective_sample_size)(values)

    np.testing.assert_allclose(weights, expected, rtol=1e-6, atol=0.0)
    np.testing.assert_allclose(ess, 1.0 / np.square(expected).sum(axis=-1), rtol=1e-6)
