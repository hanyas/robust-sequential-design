"""Shared building blocks of risk-sensitive SAC for fully-observed MDPs."""

from __future__ import annotations

from functools import partial

from flax import nnx
import jax
from jax import Array
import jax.numpy as jnp
from jax.scipy.special import logsumexp
import optax


class EntropyMult(nnx.Module):
    """Learnable scalar SAC entropy multiplier, log-parameterised."""

    def __init__(self, init_value: float = 1.0):
        self.log_value = nnx.Param(jnp.asarray(jnp.log(init_value), dtype=jnp.float32))

    @property
    def value(self) -> Array:
        return jnp.exp(self.log_value.value)


def exp_transform(v: Array, risk_param: float) -> Array:
    """Apply the exponential utility transform ``T_eta``.

    Args:
        v: Array
            Input values.
        risk_param: float
            Risk parameter. ``0`` returns ``v`` unchanged.

    Returns:
        Array
            Transformed values, same shape as ``v``.
    """
    if risk_param == 0.0:
        return v
    return jnp.expm1(risk_param * v) / risk_param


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


def masked_mean(x: Array, mask: Array) -> Array:
    """Masked mean with broadcasting over leading axes.

    Args:
        x: Array
            Values to average. May carry additional leading axes beyond
            ``mask``.
        mask: Array
            Binary mask of shape ``(T, N)``. ``1.0`` on training positions,
            ``0.0`` on burn-in.

    Returns:
        Array
            Scalar masked mean.
    """
    mask_b = jnp.broadcast_to(
        mask.reshape((1,) * (x.ndim - mask.ndim) + mask.shape),
        x.shape,
    )
    denom = jnp.maximum(jnp.sum(mask_b), 1.0)
    return jnp.sum(x * mask_b) / denom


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


def init_entropy_state(
    init_value: float,
    entropy_learning_rate: float | None,
    design_dim: int,
    max_gradient_norm: float | None = None,
) -> tuple[EntropyMult, Array, nnx.Optimizer | None]:
    """Build the SAC v2 entropy-init-multiplier state.

    Args:
        init_value: float
            Initial value of the entropy multiplier. With
            ``entropy_learning_rate=None`` this is also the fixed value used
            throughout training.
        entropy_learning_rate: float | None
            Adam learning rate for the dual update on
            ``log entropy_init_mult``. ``None`` keeps the multiplier fixed.
        design_dim: int
            Design dimensionality; the entropy target is initialised to
            ``-design_dim``.
        max_gradient_norm: float | None
            If set, clip the dual gradient's global norm before the Adam
            step; ``None`` disables clipping.

    Returns:
        tuple[EntropyMult, Array, nnx.Optimizer | None]
            The multiplier module, the entropy target as a JAX scalar,
            and the dual optimizer (``None`` when the multiplier is
            fixed).
    """
    entropy_init_mult = EntropyMult(init_value=init_value)
    entropy_target = jnp.asarray(-design_dim, jnp.float32)
    entropy_opt = (
        make_optimizer(entropy_init_mult, entropy_learning_rate, max_gradient_norm)
        if entropy_learning_rate is not None
        else None
    )
    return entropy_init_mult, entropy_target, entropy_opt


def entropy_loss(
    entropy_init_mult: EntropyMult,
    entropy_target: Array,
    log_prob: Array,
) -> Array:
    """SAC v2 dual loss for the entropy multiplier (rlkit form).

    Args:
        entropy_init_mult: EntropyMult
            Entropy-multiplier module holding ``log_value``.
        entropy_target: Array
            Target design log-probability (scalar).
        log_prob: Array
            Mean log-probability of freshly sampled designs (scalar).

    Returns:
        Array
            Scalar dual loss.
    """
    return -entropy_init_mult.log_value.value * jax.lax.stop_gradient(log_prob + entropy_target)


@nnx.jit
def update_entropy(
    entropy_init_mult: EntropyMult,
    entropy_opt: nnx.Optimizer,
    entropy_target: Array,
    log_prob: Array,
) -> Array:
    """One Adam step on ``log entropy_init_mult`` against the SAC v2 dual loss.

    Args:
        entropy_init_mult: EntropyMult
            Entropy-multiplier module, mutated in place.
        entropy_opt: nnx.Optimizer
            Optimizer wrapping ``entropy_init_mult``.
        entropy_target: Array
            Target design log-probability (scalar).
        log_prob: Array
            Mean log-probability of freshly sampled designs (scalar).

    Returns:
        Array
            Scalar dual loss.
    """

    def _loss(m):
        return entropy_loss(
            entropy_init_mult=m,
            entropy_target=entropy_target,
            log_prob=log_prob,
        )

    loss, grads = nnx.value_and_grad(_loss)(entropy_init_mult)
    entropy_opt.update(entropy_init_mult, grads)
    return loss


@partial(nnx.jit, static_argnames=("polyak_learning_rate",))
def update_target(
    targets: nnx.Module,
    critics: nnx.Module,
    polyak_learning_rate: float,
) -> None:
    """In-place Polyak averaging of the target critic.

    Args:
        targets: nnx.Module
            Target ensemble, mutated in place.
        critics: nnx.Module
            Online ensemble providing the new parameter values.
        polyak_learning_rate: float
            Soft-update step.
    """
    t_params = nnx.state(targets, nnx.Param)
    o_params = nnx.state(critics, nnx.Param)
    new_params = jax.tree.map(
        lambda o, t: polyak_learning_rate * o + (1.0 - polyak_learning_rate) * t,
        o_params,
        t_params,
    )
    nnx.update(targets, new_params)
