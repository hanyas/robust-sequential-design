"""
Risk-sensitive soft actor-critic for fully-observed MDPs.
"""

from __future__ import annotations

from functools import partial
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx
from jax import Array, random
from jax.scipy.special import logsumexp

from rsed.buffer import EpisodeBatch, EpisodeReplayBuffer
from rsed.critic import RecurrentCriticEnsemble
from rsed.envs import MDP
from rsed.policy import RecurrentGaussPolicy, UniformPolicy
from rsed.types import PRNGKey
from rsed.utils import prepend_tree


def exp_transform(v: Array, alpha: float) -> Array:
    """Apply the exponential utility transform.

    Args:
        v: Array
            Input values.
        alpha: float
            Risk sensitivity. 0 returns ``v`` unchanged.

    Returns:
        Array
            Transformed values, same shape as ``v``.
    """
    if alpha == 0.0:
        return v
    return jnp.expm1(alpha * v) / alpha


def soft_value(Y: Array, alpha: float) -> Array:
    """Sample estimate of the soft value ``V(h)`` from per-sample surrogates.

    Args:
        Y: Array
            Per-sample surrogate values, shape (M, ...).
        alpha: float
            Risk sensitivity.

    Returns:
        Array
            Soft value estimate, shape (...).
    """
    M = Y.shape[0]
    if alpha == 0.0:
        return jnp.mean(Y, axis=0)
    return (logsumexp(alpha * Y, axis=0) - jnp.log(M)) / alpha


def rollout_policy(
    rng_key: PRNGKey,
    env: MDP,
    policy: RecurrentGaussPolicy | UniformPolicy,
    num_episodes: int,
) -> dict:
    """Roll out ``num_episodes`` parallel episodes under ``policy``.

    Args:
        rng_key: PRNGKey
            Random key.
        env: MDP
            Environment providing ``init_obs``, ``dynamics_fn``, ``reward_fn``,
            and ``num_time_steps``.
        policy: RecurrentGaussPolicy | UniformPolicy
            Sampler used at every step.
        num_episodes: int
            Number of parallel episodes (N).

    Returns:
        dict
            ``observations`` of shape (N, T+1, obs_dim),
            ``designs`` of shape (N, T+1, design_dim), and
            ``rewards`` of shape (N, T).
    """

    def step_fn(carry, key):
        policy_carry, obs, prev_design = carry

        key, sub_key = random.split(key)
        next_carry, design, _ = policy.sample(sub_key, policy_carry, obs, prev_design)

        sub_keys = random.split(key, num_episodes)
        next_obs = jax.vmap(env.dynamics_fn)(sub_keys, obs, design)
        reward = jax.vmap(env.reward_fn)(obs, design)
        return (next_carry, next_obs, design), (next_obs, design, reward)

    policy_carry = policy.reset(num_episodes)
    init_obs_batch = jnp.tile(env.init_obs, (num_episodes, 1))
    init_design = jnp.zeros((num_episodes, policy.dim))

    step_keys = random.split(rng_key, env.num_time_steps)
    _, (all_obs, all_designs, all_rewards) = jax.lax.scan(
        f=step_fn,
        init=(policy_carry, init_obs_batch, init_design),
        xs=step_keys,
    )

    observations = prepend_tree(init_obs_batch, all_obs)
    designs = prepend_tree(init_design, all_designs)
    return {
        "observations": jnp.swapaxes(observations, 0, 1),
        "designs": jnp.swapaxes(designs, 0, 1),
        "rewards": jnp.swapaxes(all_rewards, 0, 1),
    }


def _masked_mean(x: Array, mask: Array) -> Array:
    """Masked mean with broadcasting over leading axes.

    Args:
        x: Array
            Values to average. May carry additional leading axes beyond
            ``mask``.
        mask: Array
            Binary mask of shape (T, N). 1.0 on training positions, 0.0 on
            burn-in.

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


@partial(
    nnx.jit,
    static_argnames=("discount", "num_action_samples", "alpha", "temperature"),
)
def compute_targets(
    rng_key: PRNGKey,
    policy: RecurrentGaussPolicy,
    target_critics: RecurrentCriticEnsemble,
    batch: EpisodeBatch,
    *,
    alpha: float,
    temperature: float,
    discount: float,
    num_action_samples: int,
) -> Array:
    """Risk-sensitive TD targets in ``exp_transform``-space, per transition.

    Args:
        rng_key: PRNGKey
            Random key for action sampling.
        policy: RecurrentGaussPolicy
            Current policy, used to sample next-state actions.
        target_critics: RecurrentCriticEnsemble
            Target critic ensemble providing the bootstrap Q-values.
        batch: EpisodeBatch
            Sampled window.
        discount: float
            Reward discount factor gamma.
        num_action_samples: int
            Number of fresh samples per state (M).
        alpha: float
            Risk sensitivity.
        temperature: float
            SAC entropy coefficient.

    Returns:
        Array
            TD targets, shape (T, N).
    """
    h_target_all = target_critics.pathwise_hidden(batch.observations, batch.designs)
    h_actor_all = policy.pathwise_hidden(batch.observations, batch.designs)

    # Transitions t = 0 .. T-1 correspond to batch indices; V_next uses h at t+1.
    h_target_next = h_target_all[1:]  # (T, N, d_h)
    h_actor_next = h_actor_all[1:]  # (T, N, d_h)

    dist, _ = policy._dist(h_actor_next)
    u_next, log_pi_next = dist.sample_and_log_prob(
        seed=rng_key, sample_shape=(num_action_samples,)
    )  # u_next: (M, T, N, d_u); log_pi_next: (M, T, N)

    q_all_next = target_critics.evaluate_ensemble_batched(h_target_next, u_next)  # (K, B, T, N)
    q_min_next = jnp.min(q_all_next, axis=0)  # (B, T, N)

    Y_next = q_min_next - temperature * log_pi_next  # (B, T, N)
    V_next = soft_value(Y_next, alpha)  # (T, N)

    td = batch.rewards + discount * batch.continuation * V_next
    return exp_transform(td, alpha)


def critic_loss(
    critics: RecurrentCriticEnsemble,
    batch: EpisodeBatch,
    targets: Array,
    alpha: float,
) -> tuple[Array, Array]:
    """MSE in ``exp_transform``-space between per-head Q and shared targets.

    Args:
        critics: RecurrentCriticEnsemble
            Online critic ensemble.
        batch: EpisodeBatch
            Sampled window.
        targets: Array
            Pre-computed TD targets in ``exp_transform``-space, shape (T, N).
        alpha: float
            Risk sensitivity.

    Returns:
        tuple[Array, Array]
            ``(loss, stop_gradient(h_curr))``. The hidden states have
            shape (T, N, hidden_dim).
    """
    h_all = critics.pathwise_hidden(batch.observations, batch.designs)  # (T+1, N, d_h)
    h_curr = h_all[:-1]  # (T, N, d_h)
    designs_curr = batch.designs[1:]  # (T, N, d_u)

    q_all = critics.evaluate_ensemble(h_curr, designs_curr)  # (K, T, N)
    pred = exp_transform(q_all, alpha)  # (K, T, N)
    sq = (pred - targets[None, :, :]) ** 2  # (K, T, N)

    loss = _masked_mean(sq, batch.loss_mask)
    return loss, jax.lax.stop_gradient(h_curr)


def actor_loss(
    rng_key: PRNGKey,
    policy: RecurrentGaussPolicy,
    critics: RecurrentCriticEnsemble,
    batch: EpisodeBatch,
    hidden: Array,
    *,
    alpha: float,
    temperature: float,
    num_action_samples: int,
) -> Array:
    """Risk-sensitive SAC actor loss.

    Args:
        rng_key: PRNGKey
            Random key for action sampling.
        policy: RecurrentGaussPolicy
            Policy whose parameters receive the gradient.
        critics: RecurrentCriticEnsemble
            Online critic ensemble (evaluated, not updated here).
        batch: EpisodeBatch
            Sampled window.
        hidden: Array
            Stop-gradient'd critic hidden states, shape (T, N, hidden_dim).
        num_action_samples: int
            Number of samples per state (M).
        alpha: float
            Risk sensitivity.
        temperature: float
            SAC entropy coefficient.

    Returns:
        Array
            Scalar actor loss.
    """
    h_actor_all = policy.pathwise_hidden(batch.observations, batch.designs)
    h_actor = h_actor_all[:-1]  # (T, N, d_h)

    dist, _ = policy._dist(h_actor)
    u_cur, log_pi_cur = dist.sample_and_log_prob(
        seed=rng_key, sample_shape=(num_action_samples,)
    )  # u_cur: (M, T, N, d_u); log_pi_cur: (M, T, N)

    q_all_cur = critics.evaluate_ensemble_batched(hidden, u_cur)  # (K, M, T, N)
    q_min_cur = jnp.min(q_all_cur, axis=0)  # (M, T, N)

    Y_cur = q_min_cur - temperature * log_pi_cur  # (M, T, N)
    return -_masked_mean(exp_transform(Y_cur, alpha), batch.loss_mask)


@partial(nnx.jit, static_argnames=("step",))
def polyak_update(
    target: RecurrentCriticEnsemble,
    online: RecurrentCriticEnsemble,
    step: float,
) -> None:
    """In-place Polyak averaging of the target critic.

    Args:
        target: RecurrentCriticEnsemble
            Target ensemble, mutated in place.
        online: RecurrentCriticEnsemble
            Online ensemble providing the new parameter values.
        step: float
            Soft-update step in [0, 1].
    """
    t_params = nnx.state(target, nnx.Param)
    o_params = nnx.state(online, nnx.Param)
    new_params = jax.tree.map(
        lambda o, t: step * o + (1.0 - step) * t,
        o_params,
        t_params,
    )
    nnx.update(target, new_params)


def initialize_buffer(
    rng_key: PRNGKey,
    env: MDP,
    init_policy: UniformPolicy,
    *,
    buffer_size: int,
    num_episodes: int,
    window_length: int = 0,
    burn_in_length: int = 0,
) -> tuple[EpisodeReplayBuffer, np.random.Generator]:
    """Create a replay buffer and warm-fill it with ``init_policy`` rollouts.

    Args:
        rng_key: PRNGKey
            Random key. Consumed for both the warm-start rollout and the
            numpy generator used by the buffer's sampling.
        env: MDP
            Environment to roll out in.
        init_policy: UniformPolicy
            Sampler used for the warm-start rollout.
        buffer_size: int
            Replay-buffer capacity in episodes.
        num_episodes: int
            Parallel episodes collected before training.
        window_length: int
            L, size of the loss-contributing tail of each sample. Pass 0 or
            ``num_time_steps`` for full-episode training.
        burn_in_length: int
            W, size of the encoder warm-up prefix (R2D2-style).

    Returns:
        tuple[EpisodeReplayBuffer, np.random.Generator]
            Warm-filled buffer and a numpy Generator used by the buffer's
            sampling routine.
    """
    buffer = EpisodeReplayBuffer(
        capacity=buffer_size,
        num_time_steps=env.num_time_steps,
        obs_dim=env.obs_dim,
        design_dim=env.design_dim,
        window_length=window_length,
        burn_in_length=burn_in_length,
    )

    rng_key, np_sub = random.split(rng_key)
    np_rng = np.random.default_rng(int(random.randint(np_sub, (), 0, 2**31 - 1)))

    init_episodes = rollout_policy(
        rng_key=rng_key,
        env=env,
        policy=init_policy,
        num_episodes=num_episodes,
    )
    buffer.push(init_episodes)
    return buffer, np_rng


@partial(nnx.jit, static_argnames=("alpha",))
def update_critic(
    critics: RecurrentCriticEnsemble,
    critic_opt: nnx.Optimizer,
    batch: EpisodeBatch,
    targets: Array,
    *,
    alpha: float,
) -> tuple[Array, Array]:
    """One critic gradient step.

    Args:
        critics: RecurrentCriticEnsemble
            Online critic ensemble, mutated in place.
        critic_opt: nnx.Optimizer
            Optimiser wrapping ``critics``.
        batch: EpisodeBatch
            Sampled window.
        targets: Array
            Pre-computed TD targets, shape (T, N).
        alpha: float
            Risk sensitivity.

    Returns:
        tuple[Array, Array]
            ``(loss, h_crit_sg)``. ``h_crit_sg`` is the stop-gradient'd
            critic hidden states from this forward pass, reusable by the
            actor update.
    """

    def _loss(c):
        return critic_loss(c, batch, targets, alpha)

    (loss, hidden), grads = nnx.value_and_grad(_loss, has_aux=True)(critics)
    critic_opt.update(critics, grads)
    return loss, hidden


@partial(nnx.jit, static_argnames=("num_action_samples", "alpha", "temperature"))
def update_policy(
    rng_key: PRNGKey,
    policy: RecurrentGaussPolicy,
    actor_opt: nnx.Optimizer,
    critics: RecurrentCriticEnsemble,
    batch: EpisodeBatch,
    hidden: Array,
    *,
    alpha: float,
    temperature: float,
    num_action_samples: int,
) -> Array:
    """One actor gradient step.

    Args:
        rng_key: PRNGKey
            Random key for action sampling.
        policy: RecurrentGaussPolicy
            Online policy, mutated in place.
        actor_opt: nnx.Optimizer
            Optimiser wrapping ``policy``.
        critics: RecurrentCriticEnsemble
            Online critic ensemble (evaluated, not updated here).
        batch: EpisodeBatch
            Sampled window.
        h_crit_sg: Array
            Stop-gradient'd critic hidden states from ``update_critic``.
        num_action_samples: int
            Number of samples per state (M).
        alpha: float
            Risk sensitivity.
        temperature: float
            SAC entropy coefficient.

    Returns:
        Array
            Scalar actor loss.
    """

    def _loss(p, c):
        return actor_loss(
            rng_key=rng_key,
            policy=p,
            critics=c,
            batch=batch,
            hidden=hidden,
            alpha=alpha,
            temperature=temperature,
            num_action_samples=num_action_samples,
        )

    loss, grads = nnx.value_and_grad(_loss, argnums=0)(policy, critics)
    actor_opt.update(policy, grads)
    return loss


def _default_callback(epoch: int, metrics: dict) -> None:
    print(f"epoch {epoch + 1:3d} | return={float(metrics['episode_return']):+.2f}")


def actor_critic(
    rng_key: PRNGKey,
    env: MDP,
    policy: RecurrentGaussPolicy,
    critics: RecurrentCriticEnsemble,
    init_policy: UniformPolicy,
    target_critics: RecurrentCriticEnsemble,
    *,
    alpha: float,
    temperature: float,
    num_epochs: int,
    num_episodes: int,
    num_init_episodes: int,
    num_gradient_steps: int,
    num_action_samples: int,
    buffer_size: int,
    batch_size: int,
    discount: float = 0.99,
    actor_lr: float = 3e-4,
    critic_lr: float = 3e-4,
    polyak_lr: float = 0.005,
    window_length: int = 0,
    burn_in_length: int = 0,
    callback: Callable | None = None,
) -> tuple[RecurrentGaussPolicy, RecurrentCriticEnsemble, RecurrentCriticEnsemble]:
    """Full MDP SAC training loop.

    The body reads linearly:

    - ``initialize_buffer`` creates the replay buffer and warm-fills it with
      ``init_policy`` rollouts.
    - Each epoch: roll out under the current ``policy``, push into the
      buffer, then for each gradient step do
      ``compute_targets`` → ``update_critic`` → ``update_policy`` →
      ``polyak_update``.

    Policy and critics must be pre-constructed by the caller;
    ``target_critics`` should be an independent copy of ``critics`` (e.g.
    ``nnx.clone(critics)``).

    Args:
        rng_key: PRNGKey
            Random key.
        env: MDP
            Environment to train on.
        init_policy: UniformPolicy
            Warm-start sampler used before any learned episodes are added.
        policy: RecurrentGaussPolicy
            Online policy, mutated in place.
        critics: RecurrentCriticEnsemble
            Online critic ensemble, mutated in place.
        target_critics: RecurrentCriticEnsemble
            Target critic ensemble, Polyak-averaged from ``critics``.
        num_epochs: int
            Number of outer iterations (collect + train).
        num_episodes: int
            Parallel episodes rolled out per epoch.
        num_init_episodes: int
            Parallel episodes collected with ``init_policy`` before
            training.
        num_gradient_steps: int
            Gradient updates performed per epoch.
        num_action_samples: int
            Designs drawn per state in the V-estimate and actor loss (M).
        buffer_size: int
            Replay-buffer capacity in episodes.
        batch_size: int
            Windows per gradient step (N).
        alpha: float
            Risk sensitivity. 0 is risk-neutral; negative is risk-averse.
        temperature: float
            SAC entropy coefficient.
        discount: float
            Reward discount factor gamma.
        actor_lr: float
            Adam learning rate for the policy.
        critic_lr: float
            Adam learning rate for the critic ensemble.
        polyak_lr: float
            Target-network soft-update step.
        window_length: int
            L, size of the loss-contributing tail of each sample. Pass 0 or
            ``num_time_steps`` for full-episode training.
        burn_in_length: int
            W, size of the encoder warm-up prefix (R2D2-style).
        callback: Callable | None
            Optional ``(epoch, metrics)`` callback. Defaults to a simple
            print.

    Returns:
        tuple[RecurrentGaussPolicy, RecurrentCriticEnsemble, RecurrentCriticEnsemble]
            ``(policy, critics, target_critics)`` after training.
    """
    actor_opt = nnx.Optimizer(policy, optax.adam(actor_lr), wrt=nnx.Param)
    critic_opt = nnx.Optimizer(critics, optax.adam(critic_lr), wrt=nnx.Param)

    rng_key, sub_key = random.split(rng_key)
    buffer, np_rng = initialize_buffer(
        rng_key=sub_key,
        env=env,
        init_policy=init_policy,
        num_episodes=num_init_episodes,
        buffer_size=buffer_size,
        window_length=window_length,
        burn_in_length=burn_in_length,
    )

    cb = callback if callback is not None else _default_callback

    for epoch in range(num_epochs):
        rng_key, sub_key = random.split(rng_key)
        episodes = rollout_policy(
            rng_key=sub_key,
            env=env,
            policy=policy,
            num_episodes=num_episodes,
        )
        buffer.push(episodes)
        episode_return = float(jnp.mean(jnp.sum(episodes["rewards"], axis=1)))

        for _ in range(num_gradient_steps):
            rng_key, target_key, actor_key = random.split(rng_key, 3)
            batch = buffer.sample(batch_size, np_rng)

            targets = compute_targets(
                rng_key=target_key,
                policy=policy,
                target_critics=target_critics,
                batch=batch,
                alpha=alpha,
                temperature=temperature,
                discount=discount,
                num_action_samples=num_action_samples,
            )
            _, hidden = update_critic(
                critics=critics,
                critic_opt=critic_opt,
                batch=batch,
                targets=targets,
                alpha=alpha,
            )
            update_policy(
                rng_key=actor_key,
                policy=policy,
                actor_opt=actor_opt,
                critics=critics,
                batch=batch,
                hidden=hidden,
                alpha=alpha,
                temperature=temperature,
                num_action_samples=num_action_samples,
            )
            polyak_update(target_critics, critics, polyak_lr)

        cb(epoch, {"episode_return": episode_return})

    return policy, critics, target_critics
