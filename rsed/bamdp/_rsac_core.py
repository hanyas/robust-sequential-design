"""Representation-independent core of risk-sensitive SAC on the BA-MDP: learner states, losses, and the fused update step."""

from __future__ import annotations

from functools import partial
from typing import Any, Callable, NamedTuple, Protocol

from flax import nnx
import jax
from jax import Array
from jax import random
import jax.numpy as jnp
from jax.scipy.special import logsumexp
import optax

from rsed.buffer import ReplayBuffer
from rsed.critic import Critic
from rsed.inference import LearnedIndependentKernel
from rsed.inference import LearnedRandomWalkKernel
from rsed.inference import TrainableKernel
from rsed.inference import train_independent_parameter_proposal
from rsed.inference import train_random_walk_parameter_proposal
from rsed.policy import Policy
from rsed.types import BeliefDynamics
from rsed.types import Rollout
from rsed.utils import batch_data


class Representation(Protocol):
    """Variant strategy: how nets consume the BA-MDP state.

    One stateless singleton per state representation (belief / pooled /
    recurrent), passed as a static argument. It adapts the generic
    algorithm to the variant's network signatures and batch layout; the
    rollout, losses, update step, and training loop are shared.
    """

    @staticmethod
    def init_buffer(
        dynamics: BeliefDynamics,
        *,
        num_time_steps: int,
        capacity: int,
        window_length: int,
        burn_in_length: int,
    ) -> ReplayBuffer: ...

    @staticmethod
    def init_carry(policy: Policy, num_sim_envs: int) -> Any: ...

    @staticmethod
    def act(
        rng_key: Array,
        policy: Policy,
        carry: Any,
        cache: Any,
        belief: Any,
        time_index: Array,
        stochastic: bool,
    ) -> tuple[Any, Array]: ...

    @staticmethod
    def encode_state(net: Any, batch: Any) -> Array: ...

    @staticmethod
    def encode_next_state(net: Any, batch: Any) -> Array: ...

    @staticmethod
    def sample(buffer: ReplayBuffer, state: Any, rng_key: Array, batch_size: int) -> Any: ...


class EntropyMult(nnx.Module):
    """Learnable scalar SAC entropy multiplier, log-parameterised."""

    def __init__(self, init_value: float = 1.0):
        self.log_value = nnx.Param(jnp.asarray(jnp.log(init_value), dtype=jnp.float32))

    @property
    def value(self) -> Array:
        return jnp.exp(self.log_value.value)


class PolicyState(NamedTuple):
    """Policy learner state.

    Fields:
        module: Policy
            Online policy, mutated in place.
        optimizer: nnx.Optimizer
            Adam optimizer over the policy's Params.
    """

    module: Policy
    optimizer: nnx.Optimizer


class CriticState(NamedTuple):
    """Critic learner state.

    Fields:
        module: Critic
            Online critic ensemble, mutated in place.
        target: Critic
            Polyak-averaged target ensemble.
        optimizer: nnx.Optimizer
            Adam optimizer over the online ensemble's Params.
    """

    module: Critic
    target: Critic
    optimizer: nnx.Optimizer


class EntropyState(NamedTuple):
    """Entropy-multiplier learner state (SAC v2 dual).

    Fields:
        module: EntropyMult
            Log-parameterised multiplier, mutated in place.
        optimizer: nnx.Optimizer | None
            Dual optimizer; ``None`` keeps the multiplier fixed.
        target: Array
            Target design log-probability (scalar), decayed per epoch.
    """

    module: EntropyMult
    optimizer: nnx.Optimizer | None
    target: Array


class ProposalState(NamedTuple):
    """Trainable belief-kernel proposal learner state.

    Fields:
        module: nnx.Module
            The learned proposal (``kernel.module``), mutated in place.
        optimizer: nnx.Optimizer
            Adam optimizer over the proposal's Params.
        train_fn: Callable
            The proposal M-step (random-walk or independent) matching the
            kernel type.
    """

    module: nnx.Module
    optimizer: nnx.Optimizer
    train_fn: Callable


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
    policy: Policy,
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
    critics: Critic,
    targets: Critic,
    learning_rate: float,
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
    )


def init_entropy_state(
    init_value: float,
    learning_rate: float | None,
    design_dim: int,
    max_gradient_norm: float | None = None,
) -> EntropyState:
    """Build the SAC v2 entropy-multiplier state.

    Args:
        init_value: float
            Initial value of the entropy multiplier. With
            ``learning_rate=None`` this is also the fixed value used
            throughout training.
        learning_rate: float | None
            Adam learning rate for the dual update on the multiplier's
            log value. ``None`` keeps the multiplier fixed.
        design_dim: int
            Design dimensionality; the entropy target is initialised to
            ``-design_dim``.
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


def init_proposal_state(
    dynamics: BeliefDynamics,
    learning_rate: float,
    max_gradient_norm: float | None = None,
) -> ProposalState | None:
    """Build proposal-learning state when the belief kernel is trainable.

    Args:
        dynamics: BeliefDynamics
            Belief dynamics; its ``kernel`` is trained when it is a
            ``TrainableKernel`` (a learned RWMH / IMH proposal). Fixed
            kernels (or kernel-free Kalman dynamics) return ``None``.
        learning_rate: float
            Adam learning rate for the proposal M-step.
        max_gradient_norm: float | None
            Global-norm clip shared with the other optimizers.

    Returns:
        ProposalState | None
            The proposal learner state, or ``None`` when the kernel is
            fixed.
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
        optimizer=make_optimizer(kernel.module, learning_rate, max_gradient_norm),
        train_fn=train_fn,
    )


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
            Binary mask matching the trailing axes of ``x``; all-ones
            reduces to a plain mean.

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


def td_targets(
    rng_key: Array,
    batch: Any,
    policy: Policy,
    targets: Critic,
    representation: Representation,
    *,
    risk_param: float,
    discount: float,
    entropy_value: Array,
    num_design_samples: int,
) -> Array:
    """Risk-sensitive TD values in ``T_eta``-space, per transition.

    Args:
        rng_key: Array
            Random key for sampling next designs.
        batch: Any
            Sampled batch matching ``representation``.
        policy: Policy
            Current online policy. Used to sample next-state designs.
        targets: Critic
            Target critic ensemble providing the bootstrap Q-values.
        representation: Representation
            State-representation strategy.
        risk_param: float
            Risk parameter.
        discount: float
            Reward discount.
        entropy_value: Array
            SAC entropy coefficient (scalar).
        num_design_samples: int
            Number of design samples per state for the risk-sensitive
            soft value estimate (M).

    Returns:
        Array
            TD values in ``T_eta``-space, shaped like ``batch.reward``.
    """
    next_policy_hidden = representation.encode_next_state(policy, batch)
    next_target_hidden = representation.encode_next_state(targets, batch)

    next_design_dist, _ = policy.head.dist(next_policy_hidden)
    sampled_next_designs, sampled_next_log_probs = next_design_dist.sample_and_log_prob(
        seed=rng_key, sample_shape=(num_design_samples,)
    )

    q_values = targets.evaluate_batched(next_target_hidden, sampled_next_designs)
    q_min = jnp.min(q_values, axis=0)

    soft_q = q_min - entropy_value * sampled_next_log_probs
    next_value = soft_value(soft_q, risk_param)

    td_values = batch.reward + discount * batch.continuation * next_value
    return exp_transform(td_values, risk_param)


def critic_loss(
    critics: Critic,
    values: Array,
    batch: Any,
    representation: Representation,
    risk_param: float,
) -> tuple[Array, Array]:
    """MSE in ``T_eta``-space between per-head Q and shared values.

    Args:
        critics: Critic
            Online critic ensemble.
        values: Array
            Pre-computed TD values in ``T_eta``-space, shaped like
            ``batch.reward``.
        batch: Any
            Sampled batch matching ``representation``.
        representation: Representation
            State-representation strategy.
        risk_param: float
            Risk parameter.

    Returns:
        tuple[Array, Array]
            ``(loss, stop_gradient(hidden))``. The hidden states are
            reused by the policy update to skip a second critic encode.
    """
    hidden = representation.encode_state(critics, batch)
    q_values = critics.evaluate(hidden, batch.design)
    squared_errors = (exp_transform(q_values, risk_param) - values[None]) ** 2
    loss = masked_mean(squared_errors, batch.loss_mask)
    return loss, jax.lax.stop_gradient(hidden)


def policy_loss(
    policy: Policy,
    critics: Critic,
    rng_key: Array,
    batch: Any,
    hidden: Array,
    representation: Representation,
    *,
    risk_param: float,
    entropy_value: Array,
    num_design_samples: int,
) -> tuple[Array, Array]:
    """Risk-sensitive SAC policy loss, evaluated at fresh policy samples.

    Args:
        policy: Policy
            Online policy whose parameters receive the gradient.
        critics: Critic
            Online critic ensemble (post-update; held constant via
            ``argnums=0`` in the calling ``value_and_grad``).
        rng_key: Array
            Random key for design sampling.
        batch: Any
            Sampled batch matching ``representation``.
        hidden: Array
            Stop-gradient'd critic hidden states from the preceding
            ``critic_loss`` forward.
        representation: Representation
            State-representation strategy.
        risk_param: float
            Risk parameter.
        entropy_value: Array
            SAC entropy coefficient (scalar).
        num_design_samples: int
            Number of design samples per state (M).

    Returns:
        tuple[Array, Array]
            ``(loss, log_prob_mean)`` — scalar policy loss and the masked
            mean log-probability of the sampled designs, used by the
            entropy update.
    """
    policy_hidden = representation.encode_state(policy, batch)
    design_dist, _ = policy.head.dist(policy_hidden)
    sampled_designs, sampled_log_probs = design_dist.sample_and_log_prob(
        seed=rng_key, sample_shape=(num_design_samples,)
    )

    q_values = critics.evaluate_batched(hidden, sampled_designs)
    q_min = jnp.min(q_values, axis=0)

    soft_q = q_min - entropy_value * sampled_log_probs
    loss = -masked_mean(exp_transform(soft_q, risk_param), batch.loss_mask)
    log_prob_mean = masked_mean(sampled_log_probs, batch.loss_mask)
    return loss, log_prob_mean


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
    return -entropy_mult.log_value.value * jax.lax.stop_gradient(log_prob + entropy_target)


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


@partial(
    nnx.jit,
    static_argnames=(
        "representation",
        "risk_param",
        "discount",
        "num_design_samples",
        "polyak_learning_rate",
    ),
)
def update_step(
    rng_key: Array,
    batch: Any,
    policy_state: PolicyState,
    critic_state: CriticState,
    entropy_state: EntropyState,
    representation: Representation,
    *,
    risk_param: float,
    discount: float,
    num_design_samples: int,
    polyak_learning_rate: float,
) -> dict[str, Array]:
    """One fused SAC update: TD targets, critic, policy, entropy dual, Polyak.

    Args:
        rng_key: Array
            Random key for design sampling.
        batch: Any
            Sampled batch matching ``representation``.
        policy_state: PolicyState
            Policy learner state, mutated in place.
        critic_state: CriticState
            Critic learner state, mutated in place.
        entropy_state: EntropyState
            Entropy learner state, mutated in place; the dual step is
            skipped when its optimizer is ``None``.
        representation: Representation
            State-representation strategy.
        risk_param: float
            Risk parameter.
        discount: float
            Reward discount.
        num_design_samples: int
            Number of design samples per state (M).
        polyak_learning_rate: float
            Target-network soft-update step.

    Returns:
        dict[str, Array]
            Scalar metrics keyed by learner section.
    """
    target_key, policy_key = random.split(rng_key)
    entropy_value = entropy_state.module.value

    values = td_targets(
        rng_key=target_key,
        batch=batch,
        policy=policy_state.module,
        targets=critic_state.target,
        representation=representation,
        risk_param=risk_param,
        discount=discount,
        entropy_value=entropy_value,
        num_design_samples=num_design_samples,
    )

    def _critic_loss(critics):
        return critic_loss(
            critics,
            values=values,
            batch=batch,
            representation=representation,
            risk_param=risk_param,
        )

    (critic_loss_value, hidden), grads = nnx.value_and_grad(_critic_loss, has_aux=True)(critic_state.module)
    critic_state.optimizer.update(critic_state.module, grads)

    def _policy_loss(policy, critics):
        return policy_loss(
            policy,
            critics,
            rng_key=policy_key,
            batch=batch,
            hidden=hidden,
            representation=representation,
            risk_param=risk_param,
            entropy_value=entropy_value,
            num_design_samples=num_design_samples,
        )

    (policy_loss_value, log_prob), grads = nnx.value_and_grad(_policy_loss, argnums=0, has_aux=True)(
        policy_state.module, critic_state.module
    )
    policy_state.optimizer.update(policy_state.module, grads)

    metrics = {
        "critic/loss": critic_loss_value,
        "policy/loss": policy_loss_value,
        "policy/log_prob": log_prob,
        "entropy/value": entropy_value,
    }

    if entropy_state.optimizer is not None:

        def _entropy_loss(module):
            return entropy_loss(module, entropy_state.target, log_prob)

        entropy_loss_value, grads = nnx.value_and_grad(_entropy_loss)(entropy_state.module)
        entropy_state.optimizer.update(entropy_state.module, grads)
        metrics["entropy/loss"] = entropy_loss_value

    update_target(critic_state.target, critic_state.module, polyak_learning_rate)
    return metrics


def flatten_belief_rows(rollout: Rollout) -> tuple[Array, Array, Array, Array, Array]:
    """Pair each rollout step's belief cloud with its history prefix.

    Rows repeat every env's full observation / design cache once per step,
    with a per-step mask selecting the valid prefix -- the RSAC analogue of
    the SMC path's ``flatten_kernel_rows`` (no history resampling here).

    Args:
        rollout: Rollout
            Collected episodes; ``beliefs`` entry ``t + 1`` is paired with
            the length-``t + 1`` history prefix (the prior belief at entry
            ``0`` carries no history and is skipped).

    Returns:
        tuple[Array, Array, Array, Array, Array]
            ``(particles, weights, observations, designs, masks)`` with
            leading axis ``N * T``.
    """
    beliefs = jax.tree.map(lambda leaf: leaf[:, 1:], rollout.beliefs)
    num_envs, num_steps = rollout.designs.shape[0], rollout.designs.shape[1]

    obs_b = jnp.broadcast_to(
        rollout.observations[:, None],
        (num_envs, num_steps, *rollout.observations.shape[1:]),
    )
    des_b = jnp.broadcast_to(
        rollout.designs[:, None],
        (num_envs, num_steps, *rollout.designs.shape[1:]),
    )
    prefix_length = jnp.arange(1, num_steps + 1)
    prefix_mask = (jnp.arange(num_steps)[None, :] < prefix_length[:, None]).astype(rollout.designs.dtype)
    masks = jnp.broadcast_to(prefix_mask[None], (num_envs, num_steps, num_steps))

    def flat(x: Array) -> Array:
        return x.reshape((num_envs * num_steps, *x.shape[2:]))

    return flat(beliefs.particles), flat(beliefs.weights), flat(obs_b), flat(des_b), flat(masks)


def update_proposal(
    rng_key: Array,
    proposal_state: ProposalState,
    rollout: Rollout,
    *,
    batch_size: int,
) -> Array:
    """Fit the learned proposal to one rollout's (belief, history) rows.

    Args:
        rng_key: Array
            Random key for mini-batching.
        proposal_state: ProposalState
            Proposal learner state, mutated in place.
        rollout: Rollout
            Collected episodes providing the (belief, history) rows.
        batch_size: int
            Mini-batch size over the flattened rows.

    Returns:
        Array
            Per-mini-batch proposal losses, shape ``(num_batches,)``.
    """
    particles, weights, observations, designs, masks = flatten_belief_rows(rollout)
    losses = []
    for batch_idx in batch_data(rng_key, weights.shape[0], batch_size):
        loss, _ = proposal_state.train_fn(
            proposal=proposal_state.module,
            optimizer=proposal_state.optimizer,
            particles=particles[batch_idx],
            weights=weights[batch_idx],
            observations=observations[batch_idx],
            designs=designs[batch_idx],
            masks=masks[batch_idx],
        )
        losses.append(loss)
    return jnp.stack(losses) if losses else jnp.zeros((0,))
