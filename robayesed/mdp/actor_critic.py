"""Risk-sensitive SAC for fully-observed MDPs with a recurrent policy and critic."""

from __future__ import annotations

from functools import partial
from typing import Callable

import jax
import jax.numpy as jnp
from flax import nnx
from jax import Array
from jax import random

from robayesed.buffer import ReplayBuffer
from robayesed.buffer import WindowBatch
from robayesed.critic import RecurrentCriticEnsemble
from robayesed.mdp._rsac_core import entropy_loss
from robayesed.mdp._rsac_core import init_critic_state
from robayesed.mdp._rsac_core import init_entropy_state
from robayesed.mdp._rsac_core import init_policy_state
from robayesed.mdp._rsac_core import shifted_exponential_mean
from robayesed.mdp._rsac_core import shifted_exponential_mse
from robayesed.mdp._rsac_core import soft_value
from robayesed.mdp._rsac_core import update_target
from robayesed.mdp.types import CriticState
from robayesed.mdp.types import EntropyState
from robayesed.mdp.types import PolicyState
from robayesed.policy import GaussRecurrentPolicy
from robayesed.types import Cache
from robayesed.types import Dynamics
from robayesed.types import MDPReward
from robayesed.types import Rollout
from robayesed.utils import tree_buffer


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
        array=mask.reshape((1,) * (x.ndim - mask.ndim) + mask.shape),
        shape=x.shape,
    )
    denom = jnp.maximum(jnp.sum(mask_b), 1.0)
    return jnp.sum(x * mask_b) / denom


@partial(
    nnx.jit,
    static_argnames=(
        "reward_fn",
        "num_time_steps",
        "num_sim_envs",
        "stochastic",
    ),
)
def collect_rollout(
    rng_key: Array,
    policy: GaussRecurrentPolicy,
    dynamics: Dynamics,
    reward_fn: MDPReward,
    *,
    slew_rate: float = 0.0,
    num_time_steps: int,
    num_sim_envs: int,
    stochastic: bool = True,
) -> Rollout:
    """Roll ``num_sim_envs`` parallel envs out for ``num_time_steps`` decisions.

    Args:
        rng_key: Array
            Random key.
        policy: Policy
            Recurrent Gaussian policy sampling one design per step.
        dynamics: Dynamics
            Sample-able transition.
        reward_fn: MDPReward
            ``reward_fn(observation, design) -> reward``.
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
            Batch-major episodes; ``beliefs`` is ``None`` for the fully
            observed MDP.
    """

    def loop_fn(carry, args):
        cache, policy_carry = carry
        key, time_index = args
        policy_key, dynamics_key = random.split(key, 2)

        observation = cache.observations[:, time_index]
        # At time_index = 0 this wraps to the cache's still-zero last design.
        prev_design = cache.designs[:, time_index - 1]
        next_carry, design_sample, design_mean = policy.sample(
            rng_key=policy_key,
            carry=policy_carry,
            observation=observation,
            design=prev_design,
        )
        design = jnp.where(stochastic, design_sample, design_mean)

        next_observation = dynamics.sample(
            rng_key=random.split(dynamics_key, num_sim_envs),
            observation=observation,
            design=design,
        )
        reward = reward_fn(observation, design)
        reward -= slew_rate * jnp.sum(jnp.square(design - prev_design), axis=-1)

        cache = cache._replace(
            observations=cache.observations.at[:, time_index + 1].set(next_observation),
            designs=cache.designs.at[:, time_index].set(design),
        )
        return (cache, next_carry), reward

    rng_key, obs_key, scan_key = random.split(rng_key, 3)

    init_obs = jax.vmap(dynamics.likelihood.init)(random.split(obs_key, num_sim_envs))
    init_carry = policy.reset(num_sim_envs)

    init_cache = Cache(
        observations=tree_buffer(init_obs, num_time_steps + 1),
        designs=jnp.zeros((num_sim_envs, num_time_steps, policy.dim)),
    )

    (cache, _), rewards = jax.lax.scan(
        f=loop_fn,
        init=(init_cache, init_carry),
        xs=(
            random.split(scan_key, num_time_steps),
            jnp.arange(num_time_steps, dtype=jnp.int32),
        ),
    )

    return Rollout(
        observations=cache.observations,
        designs=cache.designs,
        rewards=jnp.swapaxes(rewards, 0, 1),
        beliefs=None,
    )


def execute_policy(
    rng_key: Array,
    policy: GaussRecurrentPolicy,
    dynamics: Dynamics,
    reward_fn: MDPReward,
    *,
    slew_rate: float = 0.0,
    num_time_steps: int,
    num_sim_envs: int,
    stochastic: bool = True,
) -> dict:
    """Eval-only rollout in the dict layout shared with the BA-MDP trainers.

    Args:
        rng_key: Array
            Random key.
        policy: Policy
            Recurrent Gaussian policy sampling one design per step.
        dynamics: Dynamics
            Sample-able transition.
        reward_fn: MDPReward
            ``reward_fn(observation, design) -> reward``.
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
        reward_fn=reward_fn,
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
    policy: GaussRecurrentPolicy,
    targets: RecurrentCriticEnsemble,
    batch: WindowBatch,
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
        policy: Policy
            Current online policy. Used to sample next-state designs.
        targets: Critic
            Target critic ensemble providing the bootstrap Q-values.
        batch: WindowBatch
            Sampled episode windows supplying the time-major observation /
            design windows, rewards, and continuation flags.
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
            Raw TD values, shape ``(W + L, N)``.
    """
    observations = batch.observations
    designs = batch.designs
    next_policy_hidden = policy.encode_pathwise(observations, designs)[1:]
    next_target_hidden = targets.encode_pathwise(observations, designs)[1:]

    next_design_dist, _ = policy.head.dist(next_policy_hidden)
    sampled_next_designs, sampled_next_log_probs = next_design_dist.sample_and_log_prob(
        seed=rng_key, sample_shape=(num_design_samples,)
    )

    q_values = targets.evaluate_batched(next_target_hidden, sampled_next_designs)
    q_min = jnp.min(q_values, axis=0)

    soft_q = q_min - entropy_value * sampled_next_log_probs
    next_value = soft_value(soft_q, risk_param)

    td_values = batch.reward + discount * batch.continuation * next_value
    return td_values


def critic_loss(
    critics: RecurrentCriticEnsemble,
    values: Array,
    batch: WindowBatch,
    *,
    risk_param: float,
) -> tuple[Array, Array]:
    """Shifted MSE in ``T_eta``-space between per-head Q and raw TD values.

    Args:
        critics: Critic
            Online critic ensemble.
        values: Array
            Pre-computed raw TD values, shape ``(W + L, N)``.
        batch: WindowBatch
            Sampled episode windows supplying the time-major observation /
            design windows, the design taken at each step, and the burn-in
            loss mask.
        risk_param: float
            Risk parameter.

    Returns:
        tuple[Array, Array]
            ``(loss, stop_gradient(hidden))``. The hidden states are
            reused by the policy update to skip a second critic GRU scan.
    """
    designs = batch.designs
    hidden = critics.encode_pathwise(batch.observations, designs)[:-1]
    q_values = critics.evaluate(hidden, designs[1:])
    loss = shifted_exponential_mse(q_values, values[None], risk_param, mask=batch.loss_mask)
    return loss, jax.lax.stop_gradient(hidden)


def policy_loss(
    rng_key: Array,
    policy: GaussRecurrentPolicy,
    critics: RecurrentCriticEnsemble,
    critic_hidden: Array,
    batch: WindowBatch,
    *,
    risk_param: float,
    entropy_value: Array,
    num_design_samples: int,
) -> tuple[Array, Array]:
    """Risk-sensitive SAC policy loss, evaluated at fresh policy samples.

    Args:
        rng_key: Array
            Random key for design sampling.
        policy: Policy
            Online policy whose parameters receive the gradient.
        critics: Critic
            Online critic ensemble (post-update; held constant via
            ``argnums=0`` in the calling ``value_and_grad``).
        critic_hidden: Array
            Stop-gradient'd critic hidden states from the preceding
            ``critic_loss`` forward.
        batch: WindowBatch
            Sampled episode windows supplying the time-major observation /
            design windows and the burn-in loss mask.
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
    policy_hidden = policy.encode_pathwise(batch.observations, batch.designs)[:-1]
    design_dist, _ = policy.head.dist(policy_hidden)
    sampled_designs, sampled_log_probs = design_dist.sample_and_log_prob(
        seed=rng_key,
        sample_shape=(num_design_samples,),
    )

    q_values = critics.evaluate_batched(critic_hidden, sampled_designs)
    q_min = jnp.min(q_values, axis=0)

    soft_q = q_min - entropy_value * sampled_log_probs
    loss = -shifted_exponential_mean(soft_q, risk_param, mask=batch.loss_mask)
    log_prob_mean = masked_mean(sampled_log_probs, batch.loss_mask)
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
    batch: WindowBatch,
    policy_state: PolicyState,
    critic_state: CriticState,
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
        batch: WindowBatch
            Sampled episode windows.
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

    (critic_loss_value, critic_hidden), grads = nnx.value_and_grad(_critic_loss, has_aux=True)(critic_state.module)
    critic_state.optimizer.update(critic_state.module, grads)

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
        "entropy/value": entropy_value,
    }

    if entropy_state.optimizer is not None:

        def _entropy_loss(module):
            return entropy_loss(module, entropy_state.target, log_prob)

        entropy_loss_value, grads = nnx.value_and_grad(_entropy_loss)(entropy_state.module)
        entropy_state.optimizer.update(entropy_state.module, grads)
        metrics["entropy/loss"] = entropy_loss_value

    update_target(critic_state.target, critic_state.module, critic_state.polyak_step)
    return metrics


def actor_critic(
    rng_key: Array,
    policy: GaussRecurrentPolicy,
    critics: RecurrentCriticEnsemble,
    targets: RecurrentCriticEnsemble,
    dynamics: Dynamics,
    reward_fn: MDPReward,
    *,
    risk_param: float,
    discount: float = 0.99,
    slew_rate: float = 0.0,
    entropy_init_mult: float = 1.0,
    num_time_steps: int,
    num_sim_envs: int,
    max_buffer_size: int,
    min_buffer_size: int,
    window_length: int = 0,
    burn_in_length: int = 0,
    num_learning_epochs: int,
    num_shared_updates: int,
    shared_batch_size: int,
    num_design_samples: int,
    policy_learning_rate: float = 3e-4,
    critic_learning_rate: float = 3e-4,
    polyak_learning_rate: float = 0.005,
    entropy_learning_rate: float | None = 3e-4,
    entropy_decay_rate: float = 0.0,
    max_gradient_norm: float | None = None,
    evaluation_callback: Callable | None = None,
) -> GaussRecurrentPolicy:
    """Risk-sensitive SAC training loop for fully-observed MDPs.

    Args:
        rng_key: Array
            Random key.
        policy: Policy
            Recurrent Gaussian policy, mutated in place.
        critics: Critic
            Online critic ensemble, mutated in place.
        targets: Critic
            Target critic ensemble, Polyak-averaged from ``critics``.
        dynamics: Dynamics
            Sample-able transition.
        reward_fn: MDPReward
            ``reward_fn(observation, design) -> reward``.
        risk_param: float
            Risk parameter ``eta`` of the exponential utility ``T_eta``,
            used directly. ``0`` is risk-neutral; negative is
            risk-averse. Unlike the BA-MDP trainer, no Sibson ``alpha``
            conversion is applied.
        discount: float
            Reward discount factor gamma.
        slew_rate: float
            Penalty on squared changes between consecutive designs. The
            initial previous design is zero.
        entropy_init_mult: float
            Initial value of the SAC entropy multiplier. With
            ``entropy_learning_rate=None`` this is also the fixed value used
            throughout training.
        num_time_steps: int
            Episode horizon ``T``.
        num_sim_envs: int
            Parallel episodes rolled out per epoch.
        max_buffer_size: int
            Replay-buffer capacity in episodes.
        min_buffer_size: int
            Buffer fill in episodes at which the warm-up phase ends and
            gradient updates begin.
        window_length: int
            ``L``, size of the loss-contributing tail of each sampled
            window. Pass ``0`` (or ``T``) for full-episode training.
        burn_in_length: int
            ``W``, size of the encoder warm-up prefix (R2D2-style).
        num_learning_epochs: int
            Number of training epochs.
        num_shared_updates: int
            Gradient updates per epoch; each update draws one shared
            batch for the critic, policy, and entropy steps.
        shared_batch_size: int
            Episode windows per shared gradient step.
        num_design_samples: int
            Designs drawn per state in the V-estimate and policy loss (M).
        policy_learning_rate: float
            Adam learning rate for the policy.
        critic_learning_rate: float
            Adam learning rate for the critic ensemble.
        polyak_learning_rate: float
            Target-network soft-update step.
        entropy_learning_rate: float | None
            Adam learning rate for the SAC v2 dual update on
            ``log entropy_init_mult``. ``None`` keeps the multiplier fixed at
            ``entropy_init_mult``.
        entropy_decay_rate: float
            Per-epoch decrement applied to ``entropy_target``. Only takes
            effect when ``entropy_learning_rate`` is set.
        max_gradient_norm: float | None
            If set, clip the global gradient norm to this value before every
            Adam step, applied identically to the policy, critic, and entropy
            optimizers. ``None`` disables clipping.
        evaluation_callback: Callable | None
            ``fn(epoch)`` called at the start of every training epoch and
            once more after the final epoch.

    Returns:
        Policy
            The trained online policy.
    """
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
    )

    buffer = ReplayBuffer(
        obs_dim=dynamics.obs_dim,
        design_dim=dynamics.design_dim,
        capacity=max_buffer_size,
        num_time_steps=num_time_steps,
        window_length=window_length,
        burn_in_length=burn_in_length,
    )
    buffer_state = buffer.init()

    def collect(key):
        return collect_rollout(
            rng_key=key,
            policy=policy,
            dynamics=dynamics,
            reward_fn=reward_fn,
            slew_rate=slew_rate,
            num_time_steps=num_time_steps,
            num_sim_envs=num_sim_envs,
        )

    while not bool(buffer.ready(buffer_state, min_buffer_size)):
        rng_key, rollout_key = random.split(rng_key)
        buffer_state = buffer.insert(buffer_state, collect(rollout_key))

    for epoch in range(num_learning_epochs):
        if evaluation_callback is not None:
            evaluation_callback(epoch)

        rng_key, rollout_key = random.split(rng_key)
        buffer_state = buffer.insert(buffer_state, collect(rollout_key))

        for _ in range(num_shared_updates):
            rng_key, sample_key, step_key = random.split(rng_key, 3)
            batch = buffer.sample_windows(buffer_state, sample_key, shared_batch_size)
            training_step(
                rng_key=step_key,
                batch=batch,
                policy_state=policy_state,
                critic_state=critic_state,
                entropy_state=entropy_state,
                risk_param=risk_param,
                discount=discount,
                num_design_samples=num_design_samples,
            )

        if entropy_state.optimizer is not None:
            entropy_state = entropy_state._replace(target=entropy_state.target - entropy_decay_rate)

    if evaluation_callback is not None:
        evaluation_callback(num_learning_epochs)

    return policy
