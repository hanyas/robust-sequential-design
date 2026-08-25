"""Shared core of risk-sensitive SAC for fully-observed MDPs: learner states, risk transforms, the entropy dual, and the Polyak update."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import optax
from flax import nnx
from jax import Array
from jax.scipy.special import logsumexp

from robayesed.critic import RecurrentCriticEnsemble
from robayesed.mdp.types import CriticState
from robayesed.mdp.types import EntropyMult
from robayesed.mdp.types import EntropyState
from robayesed.mdp.types import PolicyState
from robayesed.policy import GaussRecurrentPolicy


def make_optimizer(
    model: nnx.Module,
    learning_rate: float,
    max_gradient_norm: float | None = None,
) -> nnx.Optimizer:
    """Adam optimizer over a module's Params, optionally global-norm clipped.

    Args:
        model: nnx.Module
            Module whose ``nnx.Param`` leaves are optimized.
        learning_rate: float
            Adam learning rate.
        max_gradient_norm: float | None
            If set, clip the gradient's global norm to this value before the
            Adam update; ``None`` disables clipping.

    Returns:
        nnx.Optimizer
            Optimizer wrapping ``model``.
    """
    tx = optax.adam(learning_rate)
    if max_gradient_norm is not None:
        tx = optax.chain(optax.clip_by_global_norm(max_gradient_norm), tx)
    return nnx.Optimizer(model, tx, wrt=nnx.Param)


def init_policy_state(
    policy: GaussRecurrentPolicy,
    learning_rate: float,
    max_gradient_norm: float | None = None,
) -> PolicyState:
    """Bundle the online policy with its optimizer.

    Args:
        policy: Policy
            Online policy.
        learning_rate: float
            Adam learning rate.
        max_gradient_norm: float | None
            Global-norm clip shared with the other optimizers.

    Returns:
        PolicyState
            The policy learner state.
    """
    return PolicyState(
        module=policy,
        optimizer=make_optimizer(policy, learning_rate, max_gradient_norm),
    )


def init_critic_state(
    critics: RecurrentCriticEnsemble,
    targets: RecurrentCriticEnsemble,
    learning_rate: float,
    polyak_step: float,
    max_gradient_norm: float | None = None,
) -> CriticState:
    """Bundle the online critic ensemble with its Polyak twin and optimizer.

    Args:
        critics: Critic
            Online critic ensemble.
        targets: Critic
            Target ensemble of the same concrete type, Polyak-averaged
            from ``critics``.
        learning_rate: float
            Adam learning rate.
        polyak_step: float
            The target ensemble's soft-update step.
        max_gradient_norm: float | None
            Global-norm clip shared with the other optimizers.

    Returns:
        CriticState
            The critic learner state.
    """
    return CriticState(
        module=critics,
        target=targets,
        optimizer=make_optimizer(critics, learning_rate, max_gradient_norm),
        polyak_step=polyak_step,
    )


def init_entropy_state(
    init_value: float,
    design_dim: int,
    learning_rate: float | None,
    max_gradient_norm: float | None = None,
) -> EntropyState:
    """Build the SAC v2 entropy-multiplier state.

    Args:
        init_value: float
            Initial value of the entropy multiplier. With
            ``learning_rate=None`` this is also the fixed value used
            throughout training.
        design_dim: int
            Design dimensionality; the entropy target is initialised to
            ``-design_dim``.
        learning_rate: float | None
            Adam learning rate for the dual update on the multiplier's
            log value. ``None`` keeps the multiplier fixed.
        max_gradient_norm: float | None
            Global-norm clip shared with the other optimizers.

    Returns:
        EntropyState
            The entropy learner state; ``optimizer`` is ``None`` when the
            multiplier is fixed.
    """
    module = EntropyMult(init_value=init_value)
    return EntropyState(
        module=module,
        optimizer=make_optimizer(module, learning_rate, max_gradient_norm) if learning_rate is not None else None,
        target=jnp.asarray(-design_dim, jnp.float32),
    )


def exp_transform(v: Array, risk_param: float) -> Array:
    """Apply the exponential utility transform ``T_eta``.

    Args:
        v: Array
            Input values.
        risk_param: float
            Risk parameter ``eta``. ``0`` returns ``v`` unchanged.

    Returns:
        Array
            Transformed values, same shape as ``v``.
    """
    if risk_param == 0.0:
        return v
    return jnp.expm1(risk_param * v) / risk_param


def _broadcast_mask(mask: Array | None, shape: tuple[int, ...]) -> Array | None:
    """Broadcast a trailing-dimension loss mask to ``shape``."""
    if mask is None:
        return None
    leading_dims = len(shape) - mask.ndim
    return jnp.broadcast_to(mask.reshape((1,) * leading_dims + mask.shape), shape)


def _masked_mean(values: Array, mask: Array | None) -> Array:
    """Mean over every entry, optionally restricted by a broadcast mask."""
    mask_b = _broadcast_mask(mask, values.shape)
    if mask_b is None:
        return jnp.mean(values)
    denom = jnp.maximum(jnp.sum(mask_b), 1.0)
    return jnp.sum(jnp.where(mask_b.astype(bool), values, 0.0)) / denom


def _masked_max(values: Array, mask: Array | None) -> Array:
    """Maximum over valid entries of ``values``."""
    mask_b = _broadcast_mask(mask, values.shape)
    if mask_b is None:
        return jnp.max(values)
    valid = mask_b.astype(bool)
    masked_max = jnp.max(jnp.where(valid, values, -jnp.inf))
    return jnp.where(jnp.any(valid), masked_max, 0.0)


def shifted_exponential_mse(
    predictions: Array,
    targets: Array,
    risk_param: float,
    mask: Array | None = None,
) -> Array:
    """Numerically stable MSE between exponential-utility transforms.

    A single stop-gradient maximum is subtracted from both exponent fields.
    The result is the ordinary transformed-space MSE multiplied by one
    positive scalar for the whole batch, so it has the same minimiser and
    gradient direction without materialising potentially overflowing values.

    Args:
        predictions: Array
            Raw critic predictions.
        targets: Array
            Raw TD targets, broadcastable to ``predictions``.
        risk_param: float
            Exponential-utility parameter eta.
        mask: Array | None
            Optional trailing-dimension mask (for recurrent burn-in).

    Returns:
        Array
            Scalar shifted transformed-space MSE.
    """
    predictions, targets = jnp.broadcast_arrays(predictions, targets)
    if risk_param == 0.0:
        return _masked_mean(jnp.square(predictions - targets), mask)

    pred_exponent = risk_param * predictions
    target_exponent = risk_param * targets
    shift = jax.lax.stop_gradient(
        jnp.maximum(
            _masked_max(pred_exponent, mask),
            _masked_max(target_exponent, mask),
        )
    )
    mask_b = _broadcast_mask(mask, pred_exponent.shape)
    if mask_b is not None:
        valid = mask_b.astype(bool)
        pred_exponent = jnp.where(valid, pred_exponent, shift)
        target_exponent = jnp.where(valid, target_exponent, shift)
    residual = (jnp.exp(pred_exponent - shift) - jnp.exp(target_exponent - shift)) / risk_param
    return _masked_mean(jnp.square(residual), mask)


def shifted_exponential_mean(
    values: Array,
    risk_param: float,
    mask: Array | None = None,
) -> Array:
    """Stable, gradient-equivalent mean exponential-utility objective.

    The additive ``-1 / eta`` term in ``T_eta`` is parameter-independent and
    omitted. Subtracting one stop-gradient maximum scales the full objective's
    gradient by a positive batch-wide constant while preserving its direction.

    Args:
        values: Array
            Raw values entering the utility transform.
        risk_param: float
            Exponential-utility parameter eta.
        mask: Array | None
            Optional trailing-dimension mask (for recurrent burn-in).

    Returns:
        Array
            Scalar shifted objective.
    """
    if risk_param == 0.0:
        return _masked_mean(values, mask)

    exponent = risk_param * values
    shift = jax.lax.stop_gradient(_masked_max(exponent, mask))
    mask_b = _broadcast_mask(mask, exponent.shape)
    if mask_b is not None:
        exponent = jnp.where(mask_b.astype(bool), exponent, shift)
    return _masked_mean(jnp.exp(exponent - shift), mask) / risk_param


def soft_value(Y: Array, risk_param: float) -> Array:
    """Sample estimate of the soft value ``V`` from per-sample surrogates.

    Args:
        Y: Array
            Per-sample surrogate values, shape ``(M, ...)``.
        risk_param: float
            Risk parameter.

    Returns:
        Array
            Soft value estimate, shape ``(...)``.
    """
    M = Y.shape[0]
    if risk_param == 0.0:
        return jnp.mean(Y, axis=0)
    return (logsumexp(risk_param * Y, axis=0) - jnp.log(M)) / risk_param


def entropy_loss(
    entropy_mult: EntropyMult,
    entropy_target: Array,
    log_prob: Array,
) -> Array:
    """SAC v2 dual loss for the entropy multiplier (rlkit form).

    Args:
        entropy_mult: EntropyMult
            Entropy-multiplier module holding ``log_value``.
        entropy_target: Array
            Target design log-probability (scalar).
        log_prob: Array
            Mean log-probability of freshly sampled designs (scalar).

    Returns:
        Array
            Scalar dual loss.
    """
    return -entropy_mult.log_value[...] * jax.lax.stop_gradient(log_prob + entropy_target)


def update_target(
    targets: nnx.Module,
    critics: nnx.Module,
    polyak_step: float,
) -> None:
    """In-place Polyak averaging of the target critic.

    Args:
        targets: nnx.Module
            Target ensemble, mutated in place.
        critics: nnx.Module
            Online ensemble providing the new parameter values.
        polyak_step: float
            Soft-update step.
    """
    target_params = nnx.state(targets, nnx.Param)
    critic_params = nnx.state(critics, nnx.Param)
    new_params = jax.tree.map(
        lambda x, y: polyak_step * x + (1.0 - polyak_step) * y,
        critic_params,
        target_params,
    )
    nnx.update(targets, new_params)
