"""Risk-sensitive SAC on the BA-MDP with a pooled-history policy and critic: learner states, rollouts, losses and training."""

from __future__ import annotations

from functools import partial
from typing import Callable
from typing import TypeVar

import jax
import jax.numpy as jnp
import optax
from flax import nnx
from jax import Array
from jax import random

from robayesed.bamdp.schedules import EntropySchedule
from robayesed.bamdp.schedules import entropy_schedule_value
from robayesed.bamdp.types import CriticState
from robayesed.bamdp.types import EntropyMult
from robayesed.bamdp.types import EntropyState
from robayesed.bamdp.types import PolicyState
from robayesed.bamdp.types import ProposalState
from robayesed.buffer import ReplayBuffer
from robayesed.buffer import TransitionBatch
from robayesed.critic import Critic
from robayesed.critic.pooling import PoolingCriticEnsemble
from robayesed.inference.imh import LearnedIndependentKernel
from robayesed.inference.rwmh import LearnedRandomWalkKernel
from robayesed.inference.types import TrainableKernel
from robayesed.numerics import exponential_mean
from robayesed.numerics import exponential_mse
from robayesed.numerics import soft_value
from robayesed.policy import Policy
from robayesed.policy.pooling import GaussPoolingPolicy
from robayesed.policy.pooling import UniformPoolingPolicy
from robayesed.proposal.training import train_independent_parameter_proposal
from robayesed.proposal.training import train_random_walk_parameter_proposal
from robayesed.types import BeliefDynamics
from robayesed.types import Cache
from robayesed.types import Rollout
from robayesed.utils import batch_data
from robayesed.utils import prepend_tree
from robayesed.utils import tree_buffer
PolicyT = TypeVar("PolicyT", bound=Policy)
CriticT = TypeVar("CriticT", bound=Critic)


def make_optimizer(
    model: nnx.Module,
    learning_rate: float | optax.Schedule,
    max_gradient_norm: float | None = None,
) -> nnx.Optimizer:
    """Adam optimizer over a module's Params, optionally global-norm clipped.

    Args:
        model: nnx.Module
            Module whose ``nnx.Param`` leaves are optimized.
        learning_rate: float | optax.Schedule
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


def make_warmup_policy(policy: Policy, design_dim: int) -> UniformPoolingPolicy:
    """Uniform warm-start policy matched to the learnable pooled policy.

    Args:
        policy: Policy
            The learnable online policy; must be a ``GaussPoolingPolicy``.
        design_dim: int
            Design dimensionality; samples are uniform on
            ``[-1, 1]^design_dim`` in normalized design coordinates.

    Returns:
        UniformPoolingPolicy
            A paramless uniform policy usable by ``collect_rollout``.
    """
    low = -jnp.ones(design_dim)
    high = jnp.ones(design_dim)
    if isinstance(policy, GaussPoolingPolicy):
        return UniformPoolingPolicy(low=low, high=high)
    raise TypeError(f"no uniform warm-up policy for {type(policy).__name__}.")


def init_policy_state(
    policy: PolicyT,
    learning_rate: float | optax.Schedule,
    max_gradient_norm: float | None = None,
) -> PolicyState[PolicyT]:
    """Bundle the online policy with its optimizer.

    Args:
        policy: Policy
            Online policy.
        learning_rate: float | optax.Schedule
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
    critics: CriticT,
    targets: CriticT,
    polyak_step: float,
    learning_rate: float | optax.Schedule,
    max_gradient_norm: float | None = None,
) -> CriticState[CriticT]:
    """Bundle the online critic ensemble with its Polyak twin and optimizer.

    Args:
        critics: Critic
            Online critic ensemble.
        targets: Critic
            Target ensemble of the same concrete type, Polyak-averaged
            from ``critics``.
        polyak_step: float
            The target ensemble's soft-update step.
        learning_rate: float | optax.Schedule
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
        polyak_step=polyak_step,
    )


def init_entropy_state(
    init_value: float,
    design_dim: int,
    learning_rate: float | None,
    max_gradient_norm: float | None = None,
    entropy_schedule: EntropySchedule | None = None,
    entropy_decay_rate: float = 0.0,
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
        entropy_schedule: EntropySchedule | None
            Optional coefficient schedule; requires disabled dual learning
            and target decay. Its epoch-zero value initializes the module.
        entropy_decay_rate: float
            Target-entropy decay, incompatible with a coefficient schedule.

    Returns:
        EntropyState
            The entropy learner state; ``optimizer`` is ``None`` for fixed
            and scheduled multipliers.
    """
    if entropy_schedule is not None:
        if not callable(entropy_schedule):
            raise TypeError("entropy_schedule must be callable")
        if learning_rate is not None or entropy_decay_rate != 0.0:
            raise ValueError("entropy_schedule requires entropy_learning_rate=None and entropy_decay_rate=0")
    initial_value = entropy_schedule_value(entropy_schedule, 0) if entropy_schedule is not None else init_value
    module = EntropyMult(init_value=initial_value)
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
    return ProposalState(
        kernel=kernel,
        optimizer=make_optimizer(kernel.module, learning_rate, max_gradient_norm),
    )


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


def flatten_belief_rows(rollout: Rollout) -> tuple[Array, Array, Array, Array, Array]:
    """Pair each rollout step's belief cloud with its history prefix.

    Rows repeat each env's full caches once per step, with a mask selecting the valid prefix.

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
    num_envs = rollout.designs.shape[0]
    num_steps = rollout.designs.shape[1]

    all_observations = jnp.broadcast_to(
        rollout.observations[:, None],
        (num_envs, num_steps, *rollout.observations.shape[1:]),
    )
    all_designs = jnp.broadcast_to(
        rollout.designs[:, None],
        (num_envs, num_steps, *rollout.designs.shape[1:]),
    )

    flat_size = num_envs * num_steps
    flat_obs = all_observations.reshape(flat_size, num_steps + 1, -1)
    flat_designs = all_designs.reshape(flat_size, num_steps, -1)
    time_indices = jnp.arange(1, num_steps + 1, dtype=jnp.int32)
    flat_time = jnp.tile(time_indices, num_envs)
    masks = (jnp.arange(num_steps) < flat_time[..., None]).astype(flat_designs.dtype)

    flat_beliefs = jax.tree.map(
        lambda x: x[:, 1:].reshape(flat_size, *x.shape[2:]),
        rollout.beliefs,
    )
    return flat_beliefs.particles, flat_beliefs.weights, flat_obs, flat_designs, masks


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
    kernel = proposal_state.kernel
    if isinstance(kernel, LearnedRandomWalkKernel):
        proposal_train_fn = train_random_walk_parameter_proposal
    elif isinstance(kernel, LearnedIndependentKernel):
        proposal_train_fn = train_independent_parameter_proposal
    else:
        raise ValueError(f"Unsupported trainable kernel: {type(kernel).__name__}")

    particles, weights, observations, designs, masks = flatten_belief_rows(rollout)
    losses = []
    for batch_idx in batch_data(rng_key, weights.shape[0], batch_size):
        loss, _ = proposal_train_fn(
            proposal=kernel.module,
            optimizer=proposal_state.optimizer,
            particles=particles[batch_idx],
            weights=weights[batch_idx],
            observations=observations[batch_idx],
            designs=designs[batch_idx],
            masks=masks[batch_idx],
        )
        losses.append(loss)
    return jnp.stack(losses) if losses else jnp.zeros((0,))


def step_mask(time_index: Array, num_time_steps: int) -> Array:
    """Prefix mask with ``time_index`` valid steps.

    Args:
        time_index: Array
            Number of completed transitions, scalar or shape ``(B,)``.
        num_time_steps: int
            Episode horizon ``T``.

    Returns:
        Array
            Binary mask of shape ``(..., num_time_steps)``.
    """
    return (jnp.arange(num_time_steps) < jnp.asarray(time_index)[..., None]).astype(jnp.float32)


@partial(
    nnx.jit,
    static_argnames=(
        "num_time_steps",
        "num_sim_envs",
        "stochastic",
    ),
)
def collect_rollout(
    rng_key: Array,
    policy: GaussPoolingPolicy | UniformPoolingPolicy,
    dynamics: BeliefDynamics,
    *,
    alpha: float,
    slew_rate: float = 0.0,
    num_time_steps: int,
    num_sim_envs: int,
    stochastic: bool = True,
) -> Rollout:
    """Roll ``num_sim_envs`` parallel envs out for ``num_time_steps`` decisions.

    Args:
        rng_key: Array
            Random key.
        policy: GaussPoolingPolicy | UniformPoolingPolicy
            Pooled-history policy sampling one design per step.
        dynamics: BeliefDynamics
            Belief-conditioned transition.
        alpha: float
            Information-objective robustness parameter threaded into ``dynamics``.
        slew_rate: float
            Penalty on squared changes between consecutive designs. The
            initial previous design is zero.
        num_time_steps: int
            Episode horizon ``T``.
        num_sim_envs: int
            Parallel envs ``N``.
        stochastic: bool
            If ``True``, sample from the policy; otherwise use the mean.

    Returns:
        Rollout
            Batch-major episodes; ``beliefs`` carries the prior belief at
            entry ``0`` followed by the ``T`` post-update beliefs.
    """

    def loop_fn(carry, args):
        cache, belief = carry
        key, time_index = args
        policy_key, dynamics_key, belief_key = random.split(key, 3)

        mask = jnp.broadcast_to(
            array=step_mask(time_index, num_time_steps),
            shape=(num_sim_envs, num_time_steps),
        )
        _, design_sample, design_mean = policy.sample(
            rng_key=policy_key,
            observations=cache.observations,
            designs=cache.designs,
            mask=mask,
        )
        design = jnp.where(stochastic, design_sample, design_mean)
        # At time_index = 0 this wraps to the cache's still-zero last design.
        previous_design = cache.designs[:, time_index - 1]

        observation = cache.observations[:, time_index]
        next_observation = dynamics.sample(
            rng_key=random.split(dynamics_key, num_sim_envs),
            alpha=alpha,
            belief=belief,
            observation=observation,
            design=design,
        )
        reward = dynamics.reward(alpha, next_observation, belief, observation, design)
        reward -= slew_rate * jnp.sum(jnp.square(design - previous_design), axis=-1)

        cache = cache._replace(
            observations=cache.observations.at[:, time_index + 1].set(next_observation),
            designs=cache.designs.at[:, time_index].set(design),
        )
        next_belief, _ = dynamics.update_belief(
            rng_key=random.split(belief_key, num_sim_envs),
            alpha=alpha,
            belief=belief,
            observations=cache.observations,
            designs=cache.designs,
            time_index=time_index + 1,
        )
        return (cache, next_belief), (reward, next_belief)

    rng_key, belief_key, obs_key, scan_key = random.split(rng_key, 4)

    init_belief = jax.vmap(lambda key: dynamics.init_belief(key, alpha=alpha))(random.split(belief_key, num_sim_envs))
    init_obs = jax.vmap(dynamics.likelihood.init)(random.split(obs_key, num_sim_envs))

    init_cache = Cache(
        observations=tree_buffer(init_obs, num_time_steps + 1),
        designs=jnp.zeros((num_sim_envs, num_time_steps, dynamics.design_dim)),
    )

    (cache, _), (rewards, beliefs) = jax.lax.scan(
        f=loop_fn,
        init=(init_cache, init_belief),
        xs=(
            random.split(scan_key, num_time_steps),
            jnp.arange(num_time_steps, dtype=jnp.int32),
        ),
    )

    beliefs = jax.tree.map(lambda leaf: jnp.swapaxes(leaf, 0, 1), prepend_tree(init_belief, beliefs))
    return Rollout(
        observations=cache.observations,
        designs=cache.designs,
        rewards=jnp.swapaxes(rewards, 0, 1),
        beliefs=beliefs,
    )


def execute_policy(
    rng_key: Array,
    policy: GaussPoolingPolicy,
    dynamics: BeliefDynamics,
    *,
    alpha: float,
    slew_rate: float = 0.0,
    num_time_steps: int,
    num_sim_envs: int,
    stochastic: bool = True,
) -> dict:
    """Eval-only rollout returned as a dict of arrays.

    Args:
        rng_key: Array
            Random key.
        policy: GaussPoolingPolicy
            Pooled-history Gaussian policy sampling one design per step.
        dynamics: BeliefDynamics
            Belief-conditioned transition.
        alpha: float
            Information-objective robustness parameter.
        slew_rate: float
            Penalty on squared changes between consecutive designs. The
            initial previous design is zero.
        num_time_steps: int
            Episode horizon ``T``.
        num_sim_envs: int
            Number of parallel simulation environments (``N``).
        stochastic: bool
            If ``True``, sample from the policy; otherwise use the mean.

    Returns:
        dict
            ``observations`` of shape ``(N, T+1, obs_dim)``,
            ``designs`` of shape ``(N, T, design_dim)`` where
            ``designs[:, t]`` is the design chosen at decision time
            ``t``, and ``rewards`` of shape ``(N, T)``.
    """
    rollout = collect_rollout(
        rng_key=rng_key,
        policy=policy,
        dynamics=dynamics,
        alpha=alpha,
        slew_rate=slew_rate,
        num_time_steps=num_time_steps,
        num_sim_envs=num_sim_envs,
        stochastic=stochastic,
    )
    return {
        "observations": rollout.observations,
        "designs": rollout.designs,
        "rewards": rollout.rewards,
    }


def bellman_targets(
    rng_key: Array,
    policy: GaussPoolingPolicy,
    targets: PoolingCriticEnsemble,
    batch: TransitionBatch,
    *,
    risk_param: float,
    discount: float,
    entropy_value: Array,
    num_design_samples: int,
) -> Array:
    """Raw risk-sensitive TD values, per transition.

    Args:
        rng_key: Array
            Random key for sampling next designs.
        policy: GaussPoolingPolicy
            Current online policy. Used to sample next-state designs.
        targets: PoolingCriticEnsemble
            Target critic ensemble providing the bootstrap Q-values.
        batch: TransitionBatch
            Sampled flat transitions supplying the observation / design
            caches, decision times, rewards, and continuation flags.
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
            Raw TD values, shape ``(B,)``.
    """
    observations = batch.observations
    designs = batch.designs
    mask = step_mask(batch.time_index + 1, designs.shape[-2])
    next_policy_hidden = policy.encode(observations=observations, designs=designs, mask=mask)
    next_target_hidden = targets.encode(observations=observations, designs=designs, mask=mask)

    next_design_dist, _ = policy.head.dist(next_policy_hidden)
    sampled_next_designs, sampled_next_log_probs = next_design_dist.sample_and_log_prob(
        seed=rng_key,
        sample_shape=(num_design_samples,),
    )

    q_values = targets.evaluate_batched(next_target_hidden, sampled_next_designs)
    q_min = jnp.min(q_values, axis=0)

    soft_q = q_min - entropy_value * sampled_next_log_probs
    next_value = soft_value(soft_q, risk_param)

    continuation = discount * batch.continuation
    next_value = jnp.where(continuation != 0.0, next_value, 0.0)
    td_values = batch.reward + continuation * next_value
    return td_values


def critic_loss(
    critics: PoolingCriticEnsemble,
    values: Array,
    batch: TransitionBatch,
    *,
    risk_param: float,
) -> tuple[Array, Array]:
    """MSE in ``T_eta``-space between per-head Q and raw TD values.

    Args:
        critics: PoolingCriticEnsemble
            Online critic ensemble.
        values: Array
            Pre-computed raw TD values, shape ``(B,)``.
        batch: TransitionBatch
            Sampled flat transitions supplying the observation / design
            caches, decision times, and the design taken at each row.
        risk_param: float
            Risk parameter.

    Returns:
        tuple[Array, Array]
            ``(loss, stop_gradient(hidden))``. These features describe the critic
            before its optimizer update; re-encode after changing its parameters.
    """
    designs = batch.designs
    mask = step_mask(batch.time_index, designs.shape[-2])
    hidden = critics.encode(observations=batch.observations, designs=designs, mask=mask)
    q_values = critics.evaluate(hidden, batch.design)
    loss = exponential_mse(q_values, values[None], risk_param)
    return loss, jax.lax.stop_gradient(hidden)


def policy_loss(
    rng_key: Array,
    policy: GaussPoolingPolicy,
    critics: PoolingCriticEnsemble,
    critic_hidden: Array,
    batch: TransitionBatch,
    *,
    risk_param: float,
    entropy_value: Array,
    num_design_samples: int,
) -> tuple[Array, Array]:
    """Risk-sensitive SAC policy loss, evaluated at fresh policy samples.

    Args:
        rng_key: Array
            Random key for design sampling.
        policy: GaussPoolingPolicy
            Online policy whose parameters receive the gradient.
        critics: PoolingCriticEnsemble
            Online critic ensemble (post-update; held constant via
            ``argnums=0`` in the calling ``value_and_grad``).
        critic_hidden: Array
            Stop-gradient critic features recomputed after the critic update.
        batch: TransitionBatch
            Sampled flat transitions supplying the observation / design
            caches and decision times.
        risk_param: float
            Risk parameter.
        entropy_value: Array
            SAC entropy coefficient (scalar).
        num_design_samples: int
            Number of design samples per state (M).

    Returns:
        tuple[Array, Array]
            ``(loss, log_prob_mean)`` — scalar policy loss and the mean
            log-probability of the sampled designs, used by the entropy
            update.
    """
    designs = batch.designs
    mask = step_mask(batch.time_index, designs.shape[-2])
    policy_hidden = policy.encode(observations=batch.observations, designs=designs, mask=mask)
    design_dist, _ = policy.head.dist(policy_hidden)
    sampled_designs, sampled_log_probs = design_dist.sample_and_log_prob(
        seed=rng_key,
        sample_shape=(num_design_samples,),
    )

    q_values = critics.evaluate_batched(critic_hidden, sampled_designs)
    q_min = jnp.min(q_values, axis=0)

    soft_q = q_min - entropy_value * sampled_log_probs
    loss = -exponential_mean(soft_q, risk_param)
    log_prob_mean = jnp.mean(sampled_log_probs)
    return loss, log_prob_mean


@partial(
    nnx.jit,
    static_argnames=(
        "risk_param",
        "discount",
        "num_design_samples",
    ),
)
def training_step(
    rng_key: Array,
    batch: TransitionBatch,
    policy_state: PolicyState[GaussPoolingPolicy],
    critic_state: CriticState[PoolingCriticEnsemble],
    entropy_state: EntropyState,
    *,
    risk_param: float,
    discount: float,
    num_design_samples: int,
) -> dict[str, Array]:
    """One fused SAC update: TD targets, critic, policy, entropy dual, Polyak.

    Args:
        rng_key: Array
            Random key for design sampling.
        batch: TransitionBatch
            Sampled flat transitions.
        policy_state: PolicyState
            Policy learner state, mutated in place.
        critic_state: CriticState
            Critic learner state, mutated in place.
        entropy_state: EntropyState
            Entropy learner state, mutated in place; the dual step is
            skipped when its optimizer is ``None``.
        risk_param: float
            Risk parameter.
        discount: float
            Reward discount.
        num_design_samples: int
            Number of design samples per state (M).

    Returns:
        dict[str, Array]
            Scalar metrics keyed by learner section.
    """
    target_key, policy_key = random.split(rng_key)
    entropy_value = entropy_state.module.value

    values = bellman_targets(
        rng_key=target_key,
        policy=policy_state.module,
        targets=critic_state.target,
        batch=batch,
        risk_param=risk_param,
        discount=discount,
        entropy_value=entropy_value,
        num_design_samples=num_design_samples,
    )

    def _critic_loss(critics):
        return critic_loss(critics, values, batch, risk_param=risk_param)

    (critic_loss_value, _), grads = nnx.value_and_grad(_critic_loss, has_aux=True)(critic_state.module)
    critic_state.optimizer.update(critic_state.module, grads)

    # The encoder was updated with the critic heads; use the same parameter
    # version for both parts of the critic during policy improvement.
    critic_hidden = jax.lax.stop_gradient(
        critic_state.module.encode(
            observations=batch.observations,
            designs=batch.designs,
            mask=step_mask(batch.time_index, batch.designs.shape[-2]),
        )
    )

    def _policy_loss(policy, critics):
        return policy_loss(
            rng_key=policy_key,
            policy=policy,
            critics=critics,
            critic_hidden=critic_hidden,
            batch=batch,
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
        "policy/action_entropy": -log_prob,
        "entropy/value": entropy_value,
        "entropy/target": entropy_state.target,
    }

    if entropy_state.optimizer is not None:

        def _entropy_loss(module):
            return entropy_loss(module, entropy_state.target, log_prob)

        entropy_loss_value, grads = nnx.value_and_grad(_entropy_loss)(entropy_state.module)
        entropy_state.optimizer.update(entropy_state.module, grads)
        metrics["entropy/loss"] = entropy_loss_value

    update_target(critic_state.target, critic_state.module, critic_state.polyak_step)
    return metrics


def train_actor_critic(
    rng_key: Array,
    policy: GaussPoolingPolicy,
    critics: PoolingCriticEnsemble,
    targets: PoolingCriticEnsemble,
    dynamics: BeliefDynamics,
    *,
    alpha: float,
    discount: float = 0.99,
    slew_rate: float = 0.0,
    entropy_init_mult: float = 1.0,
    num_time_steps: int,
    num_sim_envs: int,
    max_buffer_size: int,
    min_buffer_size: int,
    num_learning_epochs: int,
    num_shared_updates: int,
    shared_batch_size: int,
    num_design_samples: int,
    policy_learning_rate: float = 3e-4,
    critic_learning_rate: float = 3e-4,
    polyak_learning_rate: float = 0.005,
    entropy_learning_rate: float | None = 3e-4,
    entropy_decay_rate: float = 0.0,
    entropy_schedule: EntropySchedule | None = None,
    max_gradient_norm: float | None = None,
    proposal_learning_rate: float = 3e-4,
    proposal_batch_size: int | None = None,
    evaluation_callback: Callable | None = None,
    metrics_callback: Callable[[int, dict[str, Array]], None] | None = None,
) -> GaussPoolingPolicy:
    """Risk-sensitive SAC training loop on the BA-MDP, pooled variant.

    See ``robayesed.bamdp.actor_critic`` for the argument reference.

    Returns:
        GaussPoolingPolicy
            The trained online policy.
    """
    risk_param = (alpha - 1.0) / alpha

    policy_state = init_policy_state(
        policy=policy,
        learning_rate=policy_learning_rate,
        max_gradient_norm=max_gradient_norm,
    )
    critic_state = init_critic_state(
        critics=critics,
        targets=targets,
        learning_rate=critic_learning_rate,
        polyak_step=polyak_learning_rate,
        max_gradient_norm=max_gradient_norm,
    )
    entropy_state = init_entropy_state(
        init_value=entropy_init_mult,
        design_dim=dynamics.design_dim,
        learning_rate=entropy_learning_rate,
        max_gradient_norm=max_gradient_norm,
        entropy_schedule=entropy_schedule,
        entropy_decay_rate=entropy_decay_rate,
    )
    proposal_state = init_proposal_state(
        dynamics=dynamics,
        learning_rate=proposal_learning_rate,
        max_gradient_norm=max_gradient_norm,
    )
    proposal_batch = proposal_batch_size if proposal_batch_size is not None else shared_batch_size

    buffer = ReplayBuffer(
        obs_dim=dynamics.obs_dim,
        design_dim=dynamics.design_dim,
        capacity=max_buffer_size,
        num_time_steps=num_time_steps,
    )
    buffer_state = buffer.init()

    def collect(key, rollout_policy):
        return collect_rollout(
            rng_key=key,
            policy=rollout_policy,
            dynamics=dynamics,
            alpha=alpha,
            slew_rate=slew_rate,
            num_time_steps=num_time_steps,
            num_sim_envs=num_sim_envs,
        )

    warmup_policy = make_warmup_policy(policy, dynamics.design_dim)

    while not bool(buffer.ready(buffer_state, min_buffer_size)):
        rng_key, rollout_key = random.split(rng_key)
        rollout = collect(rollout_key, warmup_policy)
        buffer_state = buffer.insert(buffer_state, rollout)

        if proposal_state is not None:
            rng_key, proposal_key = random.split(rng_key)
            update_proposal(
                rng_key=proposal_key,
                proposal_state=proposal_state,
                rollout=rollout,
                batch_size=proposal_batch,
            )

    for epoch in range(num_learning_epochs):
        if entropy_schedule is not None:
            entropy_state.module.log_value[...] = jnp.log(entropy_schedule_value(entropy_schedule, epoch))
        if evaluation_callback is not None:
            evaluation_callback(epoch)

        rng_key, rollout_key = random.split(rng_key)
        rollout = collect(rollout_key, policy)
        buffer_state = buffer.insert(buffer_state, rollout)

        if proposal_state is not None:
            rng_key, proposal_key = random.split(rng_key)
            update_proposal(
                rng_key=proposal_key,
                proposal_state=proposal_state,
                rollout=rollout,
                batch_size=proposal_batch,
            )

        epoch_metrics = []
        for _ in range(num_shared_updates):
            rng_key, sample_key, step_key = random.split(rng_key, 3)
            batch = buffer.sample_transitions(buffer_state, sample_key, shared_batch_size)
            metrics = training_step(
                rng_key=step_key,
                batch=batch,
                policy_state=policy_state,
                critic_state=critic_state,
                entropy_state=entropy_state,
                risk_param=risk_param,
                discount=discount,
                num_design_samples=num_design_samples,
            )
            if metrics_callback is not None:
                epoch_metrics.append(metrics)

        if metrics_callback is not None:
            metrics_callback(
                epoch + 1, jax.tree.map(lambda *xs: jnp.stack(xs), *epoch_metrics) if epoch_metrics else {}
            )

        if entropy_state.optimizer is not None:
            entropy_state = entropy_state._replace(target=entropy_state.target - entropy_decay_rate)

    if evaluation_callback is not None:
        evaluation_callback(num_learning_epochs)

    return policy
