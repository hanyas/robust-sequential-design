"""A history encoder may only use observations that have already arrived."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from robayesed.arch import MomentsEncoder
from robayesed.arch import PoolingEncoder
from robayesed.arch import RecurrentEncoder
from robayesed.arch import SetEncoder
from robayesed.inference.statistics import weighted_quantiles
from robayesed.tokenizer import BeliefTokenizer
from robayesed.tokenizer import PairTokenizer


def _encoder(kind, tokenizer):
    if kind == "pooling":
        return PoolingEncoder(tokenizer, hidden_dim=(4,), pooling_dim=3, rngs=nnx.Rngs(12))
    if kind == "moments":
        return MomentsEncoder(tokenizer, hidden_dim=(4,), output_dim=3, rngs=nnx.Rngs(12))
    return SetEncoder(tokenizer, hidden_dim=4, num_heads=1, num_blocks=1, output_dim=3, rngs=nnx.Rngs(12))


@pytest.mark.parametrize("kind", ["pooling", "moments", "attention"])
@pytest.mark.parametrize("history_length", [0, 1, 2])
def test_future_history_entries_do_not_change_encoding_or_gradients(kind, history_length):
    encoder = _encoder(kind, PairTokenizer(1, 1))
    observations = jnp.array([[[0.0], [1.0], [2.0], [3.0]]])
    designs = jnp.array([[[0.1], [0.2], [0.3]]])
    mask = (jnp.arange(3)[None] < history_length).astype(jnp.float32)
    expected = encoder(observations, designs, mask)
    corrupted_obs = observations.at[:, history_length + 1 :].set(jnp.nan)
    corrupted_designs = designs.at[:, history_length:].set(jnp.nan)
    actual = encoder(corrupted_obs, corrupted_designs, mask)
    np.testing.assert_allclose(actual, expected, atol=2e-6)
    gradient = jax.grad(lambda x: encoder(x, corrupted_designs, mask).sum())(corrupted_obs)
    assert jnp.all(jnp.isfinite(gradient))
    np.testing.assert_array_equal(gradient[:, history_length + 1 :], 0.0)
    _, param_gradients = nnx.value_and_grad(lambda model: model(corrupted_obs, corrupted_designs, mask).sum())(encoder)
    assert all(jnp.all(jnp.isfinite(x)) for x in jax.tree.leaves(param_gradients))


@pytest.mark.parametrize("kind", ["pooling", "moments", "attention"])
def test_zero_weight_belief_particles_are_excluded(kind):
    tokenizer = BeliefTokenizer(1, jnp.zeros(1), jnp.ones(1))
    encoder = _encoder(kind, tokenizer)
    particles = jnp.array([[[2.0], [3.0], [4.0]]])
    weights = jnp.array([[0.25, 0.75, 0.0]])
    expected = encoder(particles, weights)
    np.testing.assert_allclose(encoder(particles.at[:, 2].set(jnp.nan), weights), expected, atol=2e-6)


def test_weighted_quantiles_ignore_zero_weight_interpolation_endpoints():
    values = jnp.array([[2.0], [4.0], [8.0]])
    weights = jnp.array([0.3, 0.7, 0.0])
    probabilities = jnp.array([0.0, 0.1, 0.5, 0.95, 1.0])
    expected = weighted_quantiles(values[:2], weights[:2], probabilities)
    for irrelevant in (-100.0, 3.0, 100.0, jnp.nan):
        np.testing.assert_allclose(
            weighted_quantiles(values.at[2, 0].set(irrelevant), weights, probabilities), expected
        )


def test_moments_normalize_history_masks():
    encoder = MomentsEncoder(PairTokenizer(1, 1), hidden_dim=(4,), output_dim=3, rngs=nnx.Rngs(12))
    values = jnp.array([[2.0], [4.0]])
    features = encoder._summarise(values, jnp.ones(2))
    np.testing.assert_allclose(features[:2], [3.0, 1.0])


@pytest.mark.parametrize("kind", ["pooling", "moments", "attention"])
def test_belief_encoder_is_invariant_to_joint_particle_weight_permutation(kind):
    encoder = _encoder(kind, BeliefTokenizer(1, jnp.zeros(1), jnp.ones(1), use_nominal=True))
    particles = jnp.array([[[0.2], [-0.4], [0.8]]])
    tilted = jnp.array([[0.1, 0.3, 0.6]])
    nominal = jnp.array([[0.4, 0.5, 0.1]])
    order = jnp.array([2, 0, 1])
    np.testing.assert_allclose(
        encoder(particles[:, order], tilted[:, order], nominal[:, order]),
        encoder(particles, tilted, nominal),
        atol=2e-6,
    )


def test_fast_pooling_prefixes_equal_individually_masked_histories():
    encoder = PoolingEncoder(PairTokenizer(1, 1), hidden_dim=(4,), pooling_dim=3, rngs=nnx.Rngs(12))
    observations = jnp.arange(8, dtype=jnp.float32).reshape(2, 4, 1)
    designs = jnp.arange(6, dtype=jnp.float32).reshape(2, 3, 1) * 0.1
    prefixes = encoder.prefix(observations, designs)
    for length in (1, 2, 3):
        mask = jnp.broadcast_to(jnp.arange(3) < length, (2, 3))
        np.testing.assert_allclose(prefixes[:, length - 1], encoder(observations, designs, mask), atol=2e-6)


def test_recurrent_pathwise_encoding_matches_online_carry_updates():
    encoder = RecurrentEncoder(1, 1, (4,), (4, 3), rngs=nnx.Rngs(7))
    observations = jnp.arange(8, dtype=jnp.float32).reshape(4, 2, 1) * 0.2
    designs = jnp.arange(8, dtype=jnp.float32).reshape(4, 2, 1) * 0.1
    carry = encoder.reset(2)
    hidden = []
    for observation, design in zip(observations, designs):
        carry, value = encoder(carry, observation, design)
        hidden.append(value)
    np.testing.assert_allclose(encoder.pathwise(observations, designs), jnp.stack(hidden), atol=2e-6)
