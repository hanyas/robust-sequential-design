"""Exponential utility calculations shared by the MDP and BA-MDP learners."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.special import logsumexp


def exp_transform(v: Array, risk_param: float) -> Array:
    """Exponential utility transform ``T_eta(v) = expm1(eta * v) / eta``.

    Args:
        v: Array
            Values to transform, of arbitrary shape.
        risk_param: float
            Risk parameter eta. Zero selects the identity transform.

    Returns:
        Array
            Transformed values with the same shape as ``v``.
    """
    if risk_param == 0.0:
        return v
    return jnp.expm1(risk_param * v) / risk_param


def broadcast_mask(mask: Array | None, shape: tuple[int, ...]) -> Array | None:
    """Broadcast a mask over extra leading axes.

    Args:
        mask: Array | None
            Mask whose dimensions match or broadcast to the trailing
            dimensions of ``shape``, or None for an absent mask.
        shape: tuple[int, ...]
            Target shape, with at least as many dimensions as ``mask``.

    Returns:
        Array | None
            Mask with the requested shape, or None if no mask was supplied.
    """
    if mask is None:
        return None
    return jnp.broadcast_to(mask.reshape((1,) * (len(shape) - mask.ndim) + mask.shape), shape)


def mask_values(values: Array, mask: Array | None) -> Array:
    """Replace invalid entries with zero.

    Args:
        values: Array
            Values to mask, of arbitrary shape.
        mask: Array | None
            Binary validity mask, broadcast over extra leading axes of
            ``values``. None includes every entry.

    Returns:
        Array
            Values with invalid entries set to zero, preserving the input
            shape. Returns ``values`` unchanged if no mask was supplied.
    """
    mask_b = broadcast_mask(mask, values.shape)
    return values if mask_b is None else jnp.where(mask_b.astype(bool), values, 0.0)


def masked_mean(values: Array, mask: Array | None) -> Array:
    """Mean over all valid entries.

    Args:
        values: Array
            Values to average, of arbitrary shape.
        mask: Array | None
            Binary validity mask, broadcast over extra leading axes of
            ``values``. None includes every entry.

    Returns:
        Array
            Scalar mean, or zero if the mask has no valid entries.
    """
    mask_b = broadcast_mask(mask, values.shape)
    if mask_b is None:
        return jnp.mean(values)
    return jnp.sum(mask_values(values, mask)) / jnp.maximum(jnp.sum(mask_b), 1.0)


def masked_max(values: Array, mask: Array | None) -> Array:
    """Maximum over all valid entries.

    Args:
        values: Array
            Values to reduce, of arbitrary shape.
        mask: Array | None
            Binary validity mask, broadcast over extra leading axes of
            ``values``. None includes every entry.

    Returns:
        Array
            Scalar maximum, or zero if the mask has no valid entries.
    """
    mask_b = broadcast_mask(mask, values.shape)
    if mask_b is None:
        return jnp.max(values)
    valid = mask_b.astype(bool)
    maximum = jnp.max(jnp.where(valid, values, -jnp.inf))
    return jnp.where(jnp.any(valid), maximum, 0.0)


def exponential_mse(
    predictions: Array,
    targets: Array,
    risk_param: float,
    mask: Array | None = None,
) -> Array:
    """MSE between ``T_eta(prediction)`` and ``T_eta(target)``.

    The exponential difference uses ``expm1`` to reduce cancellation.
    Invalid entries are removed before arithmetic, so masked NaNs cannot
    contaminate either the loss or its gradients. No rescaling is applied.

    Args:
        predictions: Array
            Predicted values before the exponential transform.
        targets: Array
            Target values before the exponential transform, broadcastable
            with ``predictions``.
        risk_param: float
            Risk parameter eta. Zero selects ordinary mean squared error.
        mask: Array | None
            Binary validity mask, broadcast over extra leading axes of the
            common prediction and target shape. None includes every entry.

    Returns:
        Array
            Scalar mean squared error in transformed space, or zero if the
            mask has no valid entries.
    """
    predictions, targets = jnp.broadcast_arrays(predictions, targets)
    predictions = mask_values(predictions, mask)
    targets = mask_values(targets, mask)
    if risk_param == 0.0:
        return masked_mean(jnp.square(predictions - targets), mask)

    pred_exponent = risk_param * predictions
    target_exponent = risk_param * targets
    # Factor exp(a) - exp(b) to avoid cancellation when a ~= b.
    delta = risk_param * (predictions - targets)
    gap = jnp.where(delta >= 0.0, -1.0, 1.0) * jnp.expm1(-jnp.abs(delta))
    maximum = mask_values(jnp.maximum(pred_exponent, target_exponent), mask)
    residual = jnp.exp(maximum) * gap / risk_param
    return masked_mean(jnp.square(residual), mask)


def exponential_mean(
    values: Array,
    risk_param: float,
    mask: Array | None = None,
) -> Array:
    """Mean exponential utility over valid entries, without rescaling.

    Args:
        values: Array
            Values before the exponential transform, of arbitrary shape.
        risk_param: float
            Risk parameter eta. Zero selects the ordinary mean.
        mask: Array | None
            Binary validity mask, broadcast over extra leading axes of
            ``values``. None includes every entry.

    Returns:
        Array
            Scalar mean of ``T_eta(values)``, or zero if the mask has no
            valid entries.
    """
    values = mask_values(values, mask)
    return masked_mean(exp_transform(values, risk_param), mask)


def soft_value(Y: Array, risk_param: float) -> Array:
    """Compute ``log(mean(exp(eta * Y), axis=0)) / eta`` stably near zero.

    Center in value space before multiplying by eta. For small exponent
    spreads, expm1/log1p avoid subtracting almost equal logarithms; for large
    spreads, logsumexp avoids underflow. Both branches use nonpositive inputs.

    Args:
        Y: Array
            Values with samples on axis zero, shape (num_samples, ...).
        risk_param: float
            Risk parameter eta. Zero selects the arithmetic mean over
            samples.

    Returns:
        Array
            Soft values with the sample axis removed, shape ``Y.shape[1:]``.
    """
    if risk_param == 0.0:
        return jnp.mean(Y, axis=0)
    center = jnp.min(Y, axis=0) if risk_param < 0.0 else jnp.max(Y, axis=0)
    center = jax.lax.stop_gradient(center)
    exponent = risk_param * (Y - center)
    small_spread = jnp.min(exponent, axis=0) >= -0.5
    near_zero = jnp.log1p(jnp.mean(jnp.expm1(jnp.maximum(exponent, -1.0)), axis=0))
    general = logsumexp(exponent, axis=0) - jnp.log(Y.shape[0])
    return center + jnp.where(small_spread, near_zero, general) / risk_param
