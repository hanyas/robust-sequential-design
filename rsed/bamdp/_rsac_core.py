"""Representation-independent building blocks of risk-sensitive SAC on the BA-MDP, shared by the belief / pooled / recurrent variant modules."""

from __future__ import annotations

from functools import partial
from typing import Callable, NamedTuple

from flax import nnx
import jax
from jax import Array
import jax.numpy as jnp
from jax.scipy.special import logsumexp
import optax

from rsed.inference import LearnedIndependentKernel
from rsed.inference import LearnedRandomWalkKernel
from rsed.inference import TrainableKernel
from rsed.inference import train_independent_parameter_proposal
from rsed.inference import train_random_walk_parameter_proposal
from rsed.utils import batch_data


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
            Risk parameter ``(alpha - 1) / alpha``. ``0`` returns ``v``
            unchanged.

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
    """Build the SAC v2 entropy-init-multiplier state shared by all variants.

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


class ProposalState(NamedTuple):
    """Trainable-kernel proposal-learning state (analogue of the entropy state).

    Fields:
        module: nnx.Module
            The learned proposal (``kernel.module``) fitted each epoch.
        optimizer: nnx.Optimizer
            Adam optimizer over the proposal's Params.
        train_fn: Callable
            The proposal M-step (random-walk or independent) matching the
            kernel type.
        batch_size: int
            Mini-batch size over the flattened (belief, history) rows.
    """

    module: nnx.Module
    optimizer: nnx.Optimizer
    train_fn: Callable
    batch_size: int


def init_proposal_state(
    dynamics,
    proposal_learning_rate: float,
    proposal_batch_size: int | None,
    default_batch_size: int,
    max_gradient_norm: float | None = None,
) -> ProposalState | None:
    """Build proposal-learning state when the belief kernel is trainable.

    Args:
        dynamics
            Belief dynamics; its ``kernel`` is trained when it is a
            ``TrainableKernel`` (a learned RWMH / IMH proposal). Fixed
            kernels (or kernel-free Kalman dynamics) return ``None``.
        proposal_learning_rate: float
            Adam learning rate for the proposal M-step.
        proposal_batch_size: int | None
            Mini-batch size for the proposal M-step; falls back to
            ``default_batch_size`` when ``None``.
        default_batch_size: int
            Fallback proposal batch size (the SAC ``batch_size``).
        max_gradient_norm: float | None
            Global-norm clip shared with the SAC optimizers.

    Returns:
        ProposalState | None
            The proposal state, or ``None`` when the kernel is fixed.
    """
    kernel = getattr(dynamics, "kernel", None)
    if not isinstance(kernel, TrainableKernel):
        return None
    if isinstance(kernel, LearnedRandomWalkKernel):
        train_fn = train_random_walk_parameter_proposal
    elif isinstance(kernel, LearnedIndependentKernel):
        train_fn = train_independent_parameter_proposal
    else:
        raise ValueError(f"Unsupported trainable kernel: {type(kernel).__name__}")
    return ProposalState(
        module=kernel.module,
        optimizer=make_optimizer(kernel.module, proposal_learning_rate, max_gradient_norm),
        train_fn=train_fn,
        batch_size=proposal_batch_size if proposal_batch_size is not None else default_batch_size,
    )


def flatten_belief_rows(
    beliefs,
    observations: Array,
    designs: Array,
) -> tuple[Array, Array, Array, Array, Array]:
    """Pair each rollout step's belief cloud with its history prefix.

    Rows repeat every env's full observation / design cache once per step,
    with a per-step mask selecting the valid prefix -- the RSAC analogue of
    the SMC path's ``flatten_kernel_rows`` (no history resampling here).

    Args:
        beliefs
            Per-step rollout beliefs, leading shape ``(T, N, ...)``; entry
            ``t`` is the belief after absorbing ``t + 1`` transitions.
        observations: Array
            Full per-env observation cache, shape ``(N, T + 1, obs_dim)``.
        designs: Array
            Full per-env design cache, shape ``(N, T, design_dim)``.

    Returns:
        tuple[Array, Array, Array, Array, Array]
            ``(particles, weights, observations, designs, masks)`` with
            leading axis ``T * N``.
    """
    num_envs, num_steps = designs.shape[0], designs.shape[1]
    obs_b = jnp.broadcast_to(observations[None], (num_steps, *observations.shape))
    des_b = jnp.broadcast_to(designs[None], (num_steps, *designs.shape))
    time_index = jnp.arange(1, num_steps + 1)
    step_mask = (jnp.arange(num_steps)[None, :] < time_index[:, None]).astype(designs.dtype)
    masks = jnp.broadcast_to(step_mask[:, None, :], (num_steps, num_envs, num_steps))

    def flat(x: Array) -> Array:
        return x.reshape((num_steps * num_envs, *x.shape[2:]))

    return flat(beliefs.particles), flat(beliefs.weights), flat(obs_b), flat(des_b), flat(masks)


def train_proposal_epoch(
    rng_key: Array,
    proposal_state: ProposalState,
    beliefs,
    observations: Array,
    designs: Array,
) -> Array:
    """Fit the learned proposal to one rollout's (belief, history) rows.

    Args:
        rng_key: Array
            Random key for mini-batching.
        proposal_state: ProposalState
            Proposal module, optimizer, train fn, and batch size.
        beliefs
            Per-step rollout beliefs, leading shape ``(T, N, ...)``.
        observations: Array
            Full observation cache, shape ``(N, T + 1, obs_dim)``.
        designs: Array
            Full design cache, shape ``(N, T, design_dim)``.

    Returns:
        Array
            Per-mini-batch proposal losses, shape ``(num_batches,)``.
    """
    particles, weights, obs, des, masks = flatten_belief_rows(beliefs, observations, designs)
    losses = []
    for batch_idx in batch_data(rng_key, weights.shape[0], proposal_state.batch_size):
        loss, _ = proposal_state.train_fn(
            proposal=proposal_state.module,
            optimizer=proposal_state.optimizer,
            particles=particles[batch_idx],
            weights=weights[batch_idx],
            observations=obs[batch_idx],
            designs=des[batch_idx],
            masks=masks[batch_idx],
        )
        losses.append(loss)
    return jnp.stack(losses) if losses else jnp.zeros((0,))
