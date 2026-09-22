"""Numerical regression tests for exponential RSAC objectives."""

from __future__ import annotations

import importlib
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from robayesed.bamdp import _rsac_core as bamdp_core
from robayesed.bamdp import _rsac_pooling
from robayesed.bamdp import _rsac_recurrent
from robayesed.mdp import _rsac_core as mdp_core

mdp_backend = importlib.import_module("robayesed.mdp.actor_critic")

CORES = (bamdp_core, mdp_core)
ETA = -2.03


@pytest.mark.parametrize("core", CORES)
def test_exponential_mse_matches_value_and_gradient(core) -> None:
    predictions = jnp.array([[-1.5, 0.2, 1.0], [-0.7, 0.4, 1.3]])
    targets = jnp.array([-0.4, 0.1, 0.8])

    def direct_loss(x):
        errors = core.exp_transform(x, ETA) - core.exp_transform(targets[None], ETA)
        return jnp.mean(jnp.square(errors))

    def stable_loss(x):
        return core.exponential_mse(x, targets[None], ETA)

    expected_value, expected_grad = jax.value_and_grad(direct_loss)(predictions)
    actual_value, actual_grad = jax.value_and_grad(stable_loss)(predictions)

    assert jnp.allclose(actual_value, expected_value, rtol=2e-5)
    assert jnp.allclose(actual_grad, expected_grad, rtol=2e-5, atol=1e-7)


@pytest.mark.parametrize("core", CORES)
def test_exponential_mean_matches_value_and_gradient(core) -> None:
    values = jnp.array([[-1.5, 0.2, 1.0], [-0.7, 0.4, 1.3]])

    def direct_objective(x):
        return jnp.mean(core.exp_transform(x, ETA))

    def stable_objective(x):
        return core.exponential_mean(x, ETA)

    expected_value, expected_grad = jax.value_and_grad(direct_objective)(values)
    actual_value, actual_grad = jax.value_and_grad(stable_objective)(values)

    assert jnp.allclose(actual_value, expected_value, rtol=2e-5)
    assert jnp.allclose(actual_grad, expected_grad, rtol=2e-5, atol=1e-7)


@pytest.mark.parametrize("core", CORES)
def test_exponential_objectives_ignore_extreme_masked_entries(core) -> None:
    predictions = jnp.array(
        [
            [[-2.0, -1e6], [-1.0, -1e6]],
            [[-1.5, -1e6], [-0.5, -1e6]],
        ]
    )
    targets = jnp.zeros((1, 2, 2))
    policy_values = predictions.copy()
    mask = jnp.array([[1.0, 0.0], [1.0, 0.0]])

    mse_value, mse_grad = jax.value_and_grad(lambda x: core.exponential_mse(x, targets, ETA, mask))(predictions)
    mean_value, mean_grad = jax.value_and_grad(lambda x: core.exponential_mean(x, ETA, mask))(policy_values)

    assert jnp.isfinite(mse_value)
    assert jnp.all(jnp.isfinite(mse_grad))
    assert jnp.isfinite(mean_value)
    assert jnp.all(jnp.isfinite(mean_grad))
    assert jnp.all(mse_grad[..., 1] == 0.0)
    assert jnp.all(mean_grad[..., 1] == 0.0)


@pytest.mark.parametrize("core", CORES)
def test_exponential_objectives_reduce_to_risk_neutral_losses(core) -> None:
    predictions = jnp.array([[1.0, 2.0], [3.0, 4.0]])
    targets = jnp.array([[0.0, 1.0]])
    mask = jnp.array([[1.0, 0.0], [1.0, 0.0]])

    mse = core.exponential_mse(predictions, targets, 0.0, mask)
    mean = core.exponential_mean(predictions, 0.0, mask)

    expected_errors = jnp.array([1.0, 3.0])
    expected_values = jnp.array([1.0, 3.0])
    assert jnp.allclose(mse, jnp.mean(jnp.square(expected_errors)))
    assert jnp.allclose(mean, jnp.mean(expected_values))


@pytest.mark.parametrize("backend", [_rsac_pooling, _rsac_recurrent, mdp_backend])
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


@pytest.mark.parametrize("core", CORES)
@pytest.mark.parametrize("eta", [-1e-8, -1e-6, -0.25, -20.0, 1e-8, 0.25])
def test_soft_value_matches_double_precision_reference_and_gradient(core, eta):
    values = np.array([[1.0, -2.0], [3.0, 4.0], [2.0, 0.0]])
    center = values.mean(axis=0)
    reference = center + np.log1p(np.expm1(eta * (values - center)).mean(axis=0)) / eta
    actual = core.soft_value(jnp.asarray(values), eta)
    np.testing.assert_allclose(actual, reference, rtol=2e-6, atol=2e-6)
    gradient = jax.grad(lambda x: core.soft_value(x, eta).sum())(jnp.asarray(values))
    np.testing.assert_allclose(gradient, jax.nn.softmax(eta * jnp.asarray(values), axis=0), atol=2e-6)


@pytest.mark.parametrize("core", CORES)
@pytest.mark.parametrize("eta", [-1e-8, -1e-6, 1e-8])
def test_near_zero_transformed_mse_matches_double_precision(core, eta):
    predictions = np.array([1.0, 3.0])
    targets = np.array([0.0, 0.0])
    residual = (np.expm1(eta * predictions) - np.expm1(eta * targets)) / eta
    reference = np.mean(residual**2)
    value, gradient = jax.value_and_grad(lambda x: core.exponential_mse(x, jnp.asarray(targets), eta))(
        jnp.asarray(predictions)
    )
    np.testing.assert_allclose(value, reference, rtol=2e-6)
    expected_gradient = residual * np.exp(eta * predictions)
    np.testing.assert_allclose(gradient, expected_gradient, rtol=2e-6)


@pytest.mark.parametrize("core", CORES)
@pytest.mark.parametrize("eta", [0.0, -0.25])
def test_nonfinite_burn_in_values_have_zero_loss_gradient(core, eta):
    predictions = jnp.array([1.0, jnp.nan, jnp.inf])
    targets = jnp.array([0.0, jnp.nan, -jnp.inf])
    mask = jnp.array([1.0, 0.0, 0.0])
    for fn in (
        lambda x: core.exponential_mse(x, targets, eta, mask),
        lambda x: core.exponential_mean(x, eta, mask),
    ):
        value, gradient = jax.value_and_grad(fn)(predictions)
        assert jnp.isfinite(value)
        assert jnp.all(jnp.isfinite(gradient))
        np.testing.assert_array_equal(gradient[1:], 0.0)


def test_random_target_population_optimum_does_not_depend_on_batch_partition():
    # Two equally likely Bellman targets: E[T(Y)] = T(Q*) exactly.
    eta = -1.0
    targets = jnp.array([0.0, 2.0])
    optimum = jnp.log(jnp.mean(jnp.exp(eta * targets))) / eta
    loss = lambda q, y: bamdp_core.exponential_mse(q, y, eta)
    separate = jax.vmap(jax.grad(loss), in_axes=(None, 0))(optimum, targets).mean()
    together = jax.grad(loss)(optimum, targets)
    np.testing.assert_allclose(separate, 0.0, atol=2e-7)
    np.testing.assert_allclose(together, separate, atol=2e-7)


def test_actor_population_gradient_does_not_depend_on_batch_partition():
    eta = -0.7
    returns = jnp.array([-1.0, 2.0, 0.5, 3.0])
    objective = lambda parameter, batch: bamdp_core.exponential_mean(parameter * batch, eta)
    separate = jax.vmap(jax.grad(objective), in_axes=(None, 0))(0.4, returns).mean()
    together = jax.grad(objective)(0.4, returns)
    expected = jnp.mean(returns * jnp.exp(eta * 0.4 * returns))
    np.testing.assert_allclose(separate, expected, rtol=2e-6)
    np.testing.assert_allclose(together, expected, rtol=2e-6)
