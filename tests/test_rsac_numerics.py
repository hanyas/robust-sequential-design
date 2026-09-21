"""Numerical regression tests for shifted exponential RSAC objectives."""

from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import pytest

from robayesed.bamdp import _rsac_core as bamdp_core
from robayesed.bamdp import _rsac_pooling
from robayesed.bamdp import _rsac_recurrent
from robayesed.mdp import _rsac_core as mdp_core

CORES = (bamdp_core, mdp_core)
ETA = -2.03


@pytest.mark.parametrize("core", CORES)
def test_shifted_exponential_mse_preserves_gradient_direction(core) -> None:
    predictions = jnp.array([[-1.5, 0.2, 1.0], [-0.7, 0.4, 1.3]])
    targets = jnp.array([-0.4, 0.1, 0.8])

    def unshifted_loss(x):
        errors = core.exp_transform(x, ETA) - core.exp_transform(targets[None], ETA)
        return jnp.mean(jnp.square(errors))

    def shifted_loss(x):
        return core.shifted_exponential_mse(x, targets[None], ETA)

    unshifted_value, unshifted_grad = jax.value_and_grad(unshifted_loss)(predictions)
    shifted_value, shifted_grad = jax.value_and_grad(shifted_loss)(predictions)

    pred_exponent = ETA * predictions
    target_exponent = ETA * jnp.broadcast_to(targets[None], predictions.shape)
    shift = jnp.maximum(jnp.max(pred_exponent), jnp.max(target_exponent))
    scale = jnp.exp(-2.0 * shift)

    assert jnp.allclose(shifted_value, scale * unshifted_value, rtol=2e-5)
    assert jnp.allclose(shifted_grad, scale * unshifted_grad, rtol=2e-5, atol=1e-7)


@pytest.mark.parametrize("core", CORES)
def test_shifted_exponential_mean_preserves_gradient_direction(core) -> None:
    values = jnp.array([[-1.5, 0.2, 1.0], [-0.7, 0.4, 1.3]])

    def unshifted_objective(x):
        return jnp.mean(core.exp_transform(x, ETA))

    def shifted_objective(x):
        return core.shifted_exponential_mean(x, ETA)

    unshifted_grad = jax.grad(unshifted_objective)(values)
    shifted_grad = jax.grad(shifted_objective)(values)
    scale = jnp.exp(-jnp.max(ETA * values))

    assert jnp.allclose(shifted_grad, scale * unshifted_grad, rtol=2e-5, atol=1e-7)


@pytest.mark.parametrize("core", CORES)
def test_shifted_objectives_and_gradients_stay_finite_for_extreme_inputs(core) -> None:
    predictions = jnp.array([[-100.0, -24.0], [-80.0, -20.0]])
    targets = jnp.array([[0.0, 1.0]])
    policy_values = jnp.array([[-100.0, -50.0], [-80.0, -40.0]])

    mse_value, mse_grad = jax.value_and_grad(lambda x: core.shifted_exponential_mse(x, targets, ETA))(predictions)
    mean_value, mean_grad = jax.value_and_grad(lambda x: core.shifted_exponential_mean(x, ETA))(policy_values)

    assert jnp.isfinite(mse_value)
    assert jnp.all(jnp.isfinite(mse_grad))
    assert jnp.isfinite(mean_value)
    assert jnp.all(jnp.isfinite(mean_grad))


@pytest.mark.parametrize("core", CORES)
def test_shifted_objectives_ignore_extreme_masked_entries(core) -> None:
    predictions = jnp.array(
        [
            [[-2.0, -1e6], [-1.0, -1e6]],
            [[-1.5, -1e6], [-0.5, -1e6]],
        ]
    )
    targets = jnp.zeros((1, 2, 2))
    policy_values = predictions.copy()
    mask = jnp.array([[1.0, 0.0], [1.0, 0.0]])

    mse_value, mse_grad = jax.value_and_grad(lambda x: core.shifted_exponential_mse(x, targets, ETA, mask))(predictions)
    mean_value, mean_grad = jax.value_and_grad(lambda x: core.shifted_exponential_mean(x, ETA, mask))(policy_values)

    assert jnp.isfinite(mse_value)
    assert jnp.all(jnp.isfinite(mse_grad))
    assert jnp.isfinite(mean_value)
    assert jnp.all(jnp.isfinite(mean_grad))
    assert jnp.all(mse_grad[..., 1] == 0.0)
    assert jnp.all(mean_grad[..., 1] == 0.0)


@pytest.mark.parametrize("core", CORES)
def test_shifted_objectives_reduce_to_risk_neutral_losses(core) -> None:
    predictions = jnp.array([[1.0, 2.0], [3.0, 4.0]])
    targets = jnp.array([[0.0, 1.0]])
    mask = jnp.array([[1.0, 0.0], [1.0, 0.0]])

    mse = core.shifted_exponential_mse(predictions, targets, 0.0, mask)
    mean = core.shifted_exponential_mean(predictions, 0.0, mask)

    expected_errors = jnp.array([1.0, 3.0])
    expected_values = jnp.array([1.0, 3.0])
    assert jnp.allclose(mse, jnp.mean(jnp.square(expected_errors)))
    assert jnp.allclose(mean, jnp.mean(expected_values))


@pytest.mark.parametrize("backend", [_rsac_pooling, _rsac_recurrent])
@pytest.mark.parametrize("risk_param", [0.0, -0.25])
@pytest.mark.parametrize("discount", [0.0, 1.0])
def test_terminal_targets_ignore_nonfinite_bootstrap_values(backend, risk_param, discount) -> None:
    shape = (2,) if backend is _rsac_pooling else (2, 2)
    hidden = jnp.zeros((*shape, 1))

    def sample_and_log_prob(*, seed, sample_shape):
        return jnp.zeros((*sample_shape, *shape, 2)), jnp.zeros((*sample_shape, *shape))

    head = SimpleNamespace(dist=lambda x: (SimpleNamespace(sample_and_log_prob=sample_and_log_prob), None))
    policy = SimpleNamespace(
        encode=lambda **kwargs: hidden,
        encode_pathwise=lambda *args: jnp.zeros((3, 2, 1)),
        head=head,
    )
    next_values = jnp.broadcast_to(jnp.array([jnp.nan, 2.0]), shape)
    targets = SimpleNamespace(
        encode=lambda **kwargs: hidden,
        encode_pathwise=lambda *args: jnp.zeros((3, 2, 1)),
        evaluate_batched=lambda *args: jnp.broadcast_to(next_values, (2, 2, *shape)),
    )
    batch = SimpleNamespace(
        observations=jnp.zeros((2, 3, 1)),
        designs=jnp.zeros((2, 2, 2)),
        time_index=jnp.zeros(2),
        reward=jnp.ones(shape),
        continuation=jnp.broadcast_to(jnp.array([0.0, 1.0]), shape),
    )
    result = backend.bellman_targets(
        jax.random.PRNGKey(0),
        policy,
        targets,
        batch,
        risk_param=risk_param,
        discount=discount,
        entropy_value=jnp.array(0.0),
        num_design_samples=2,
    )
    assert jnp.all(jnp.isfinite(result))
    assert jnp.allclose(result, 1.0 + discount * batch.continuation * 2.0)
