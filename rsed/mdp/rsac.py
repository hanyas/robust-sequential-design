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
from rsed.critic import Critic
from rsed.policy import Policy
from rsed.types import Dynamics, MDPReward, PRNGKey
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


@partial(nnx.jit, static_argnames=("reward_fn", "num_time_steps", "num_episodes", "stochastic"))
def execute_policy(
    rng_key: PRNGKey,
    policy: Policy,
    init_obs: Array,
    dynamics: Dynamics,
    reward_fn: MDPReward,
    num_time_steps: int,
    num_episodes: int,
    stochastic: bool = True,
) -> dict:
    """Roll out ``num_episodes`` parallel episodes under ``policy``.

    Args:
        rng_key: PRNGKey
            Random key.
        policy: Policy
            Sampler used at every step.
        init_obs: Array
            Initial observation, shape ``(obs_dim,)``.
        dynamics: Dynamics
            Sample-able transition; ``dynamics.sample(keys, obs, design)``
            advances the state batched over the leading axis.
        reward_fn: MDPReward
            ``reward_fn(obs, design) -> reward`` batched over the leading axis.
        num_episodes: int
            Number of parallel episodes (N).
        num_time_steps: int
            Number of time steps per episode.

    Returns:
        dict
            ``observations`` of shape (N, T+1, obs_dim),
            ``designs`` of shape (N, T+1, design_dim), and
            ``rewards`` of shape (N, T).
    """

    def step_fn(carry, key):
        policy_carry, obs, prev_design = carry

        key, sub_key = random.split(key)
        next_carry, design_sample, design_mean = policy.sample(sub_key, policy_carry, obs, prev_design)
        design = jnp.where(stochastic, design_sample, design_mean)

        sub_keys = random.split(key, num_episodes)
        next_obs = dynamics.sample(sub_keys, obs, design)
        reward = reward_fn(obs, design)
        return (next_carry, next_obs, design), (next_obs, design, reward)

    init_obs_batch = jnp.broadcast_to(init_obs, (num_episodes, *init_obs.shape))
    policy_carry = policy.reset(num_episodes)
    init_design = jnp.zeros((num_episodes, policy.dim))

    step_keys = random.split(rng_key, num_time_steps)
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
    static_argnames=("discount", "num_action_samples", "alpha", "entropy_mult"),
)
def target_values(
    rng_key: PRNGKey,
    policy: Policy,
    target_critics: Critic,
    batch: EpisodeBatch,
    *,
    alpha: float,
    entropy_mult: float,
    discount: float,
    num_action_samples: int,
) -> Array:
    """Risk-sensitive TD targets in ``exp_transform``-space, per transition.

    Args:
        rng_key: PRNGKey
            Random key for action sampling.
        policy: Policy
            Current policy, used to sample next-state actions.
        target_critics: Critic
            Target critic ensemble providing the bootstrap Q-values.
        batch: EpisodeBatch
            Sampled window.
        discount: float
            Reward discount factor gamma.
        num_action_samples: int
            Number of fresh samples per state (M).
        alpha: float
            Risk sensitivity.
        entropy_mult: float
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

    Y_next = q_min_next - entropy_mult * log_pi_next  # (B, T, N)
    V_next = soft_value(Y_next, alpha)  # (T, N)

    td = batch.rewards + discount * batch.continuation * V_next
    return exp_transform(td, alpha)


def critic_loss(
    critics: Critic,
    batch: EpisodeBatch,
    targets: Array,
    alpha: float,
) -> tuple[Array, Array]:
    """MSE in ``exp_transform``-space between per-head Q and shared targets.

    Args:
        critics: Critic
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
    policy: Policy,
    critics: Critic,
    batch: EpisodeBatch,
    hidden: Array,
    *,
    alpha: float,
    entropy_mult: float,
    num_action_samples: int,
) -> Array:
    """Risk-sensitive SAC actor loss.

    Args:
        rng_key: PRNGKey
            Random key for action sampling.
        policy: Policy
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
        entropy_mult: float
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

    Y_cur = q_min_cur - entropy_mult * log_pi_cur  # (M, T, N)
    return -_masked_mean(exp_transform(Y_cur, alpha), batch.loss_mask)


@partial(nnx.jit, static_argnames=("step",))
def polyak_update(
    target: Critic,
    online: Critic,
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
    init_policy: Policy,
    init_obs: Array,
    dynamics: Dynamics,
    reward_fn: MDPReward,
    num_time_steps: int,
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
        init_policy: Policy
            Sampler used for the warm-start rollout.
        init_obs: Array
            Initial observation, shape ``(obs_dim,)``.
        dynamics: Dynamics
            Sample-able transition.
        reward_fn: MDPReward
            ``reward_fn(obs, design) -> reward``.
        num_time_steps: int
            Trajectory length T.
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
        num_time_steps=num_time_steps,
        obs_dim=dynamics.obs_dim,
        design_dim=dynamics.design_dim,
        window_length=window_length,
        burn_in_length=burn_in_length,
    )

    rng_key, np_sub = random.split(rng_key)
    np_rng = np.random.default_rng(int(random.randint(np_sub, (), 0, 2**31 - 1)))

    init_episodes = execute_policy(
        rng_key=rng_key,
        policy=init_policy,
        init_obs=init_obs,
        dynamics=dynamics,
        reward_fn=reward_fn,
        num_time_steps=num_time_steps,
        num_episodes=num_episodes,
    )
    buffer.push(init_episodes)
    return buffer, np_rng


@partial(nnx.jit, static_argnames=("alpha",))
def update_critic(
    critics: Critic,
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


@partial(nnx.jit, static_argnames=("num_action_samples", "alpha", "entropy_mult"))
def update_policy(
    rng_key: PRNGKey,
    policy: Policy,
    actor_opt: nnx.Optimizer,
    critics: Critic,
    batch: EpisodeBatch,
    hidden: Array,
    *,
    alpha: float,
    entropy_mult: float,
    num_action_samples: int,
) -> Array:
    """One actor gradient step.

    Args:
        rng_key: PRNGKey
            Random key for action sampling.
        policy: Policy
            Online policy, mutated in place.
        actor_opt: nnx.Optimizer
            Optimiser wrapping ``policy``.
        critics: Critic
            Online critic ensemble (evaluated, not updated here).
        batch: EpisodeBatch
            Sampled window.
        h_crit_sg: Array
            Stop-gradient'd critic hidden states from ``update_critic``.
        num_action_samples: int
            Number of samples per state (M).
        alpha: float
            Risk sensitivity.
        entropy_mult: float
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
            entropy_mult=entropy_mult,
            num_action_samples=num_action_samples,
        )

    loss, grads = nnx.value_and_grad(_loss, argnums=0)(policy, critics)
    actor_opt.update(policy, grads)
    return loss


def _detach_module(m):
    """Return a copy of ``m`` whose ``Param`` leaves are ``stop_gradient``'d.

    Used to block gradients from flowing into a module's parameters while
    keeping grads through any traced tensors passed in as arguments.
    """
    graphdef, state = nnx.split(m, nnx.Param)
    state = jax.tree.map(jax.lax.stop_gradient, state)
    return nnx.merge(graphdef, state)


def _combined_loss(
    policy: Policy,
    critics: Critic,
    target_critics: Critic,
    batch: EpisodeBatch,
    target_key: PRNGKey,
    actor_key: PRNGKey,
    alpha: float,
    entropy_mult: float,
    discount: float,
    num_action_samples: int,
) -> tuple[Array, tuple[Array, Array]]:
    """Joint critic + actor loss that reuses one policy GRU forward.

    The policy's ``pathwise_hidden`` is computed once. The slice used by the
    target branch is wrapped in ``stop_gradient`` so the TD target does not
    contribute to the policy gradient. The actor branch uses a
    ``_detach_module``'d copy of the critic so the actor loss does not
    contribute to the critic gradient. Net result: one ``nnx.value_and_grad``
    call with ``argnums=(0, 1)`` gives clean actor and critic gradients from
    a shared forward pass.

    Semantic note: the critic evaluated in the actor loss is the
    pre-update critic (both losses share the same forward). ``_actor_critic``
    uses the post-update critic. In practice this is a minor deviation.
    """
    h_actor_all = policy.pathwise_hidden(batch.observations, batch.designs)
    h_crit_all = critics.pathwise_hidden(batch.observations, batch.designs)
    h_target_all = target_critics.pathwise_hidden(batch.observations, batch.designs)

    h_actor_next_sg = jax.lax.stop_gradient(h_actor_all[1:])
    dist_next, _ = policy._dist(h_actor_next_sg)
    u_next, log_pi_next = dist_next.sample_and_log_prob(seed=target_key, sample_shape=(num_action_samples,))
    u_next_sg = jax.lax.stop_gradient(u_next)
    log_pi_next_sg = jax.lax.stop_gradient(log_pi_next)
    q_all_next = target_critics.evaluate_ensemble_batched(h_target_all[1:], u_next_sg)
    q_min_next = jnp.min(q_all_next, axis=0)
    Y_next = q_min_next - entropy_mult * log_pi_next_sg
    V_next = soft_value(Y_next, alpha)
    td = batch.rewards + discount * batch.continuation * V_next
    targets = jax.lax.stop_gradient(exp_transform(td, alpha))

    h_curr = h_crit_all[:-1]
    designs_curr = batch.designs[1:]
    q_all = critics.evaluate_ensemble(h_curr, designs_curr)
    pred = exp_transform(q_all, alpha)
    sq = (pred - targets[None, :, :]) ** 2
    critic_loss_val = _masked_mean(sq, batch.loss_mask)

    critics_det = _detach_module(critics)
    h_actor = h_actor_all[:-1]
    dist, _ = policy._dist(h_actor)
    u_cur, log_pi_cur = dist.sample_and_log_prob(seed=actor_key, sample_shape=(num_action_samples,))
    h_crit_sg = jax.lax.stop_gradient(h_crit_all[:-1])
    q_all_cur = critics_det.evaluate_ensemble_batched(h_crit_sg, u_cur)
    q_min_cur = jnp.min(q_all_cur, axis=0)
    Y_cur = q_min_cur - entropy_mult * log_pi_cur
    actor_loss_val = -_masked_mean(exp_transform(Y_cur, alpha), batch.loss_mask)

    total = critic_loss_val + actor_loss_val
    return total, (critic_loss_val, actor_loss_val)


@partial(
    nnx.jit,
    static_argnames=("alpha", "entropy_mult", "discount", "num_action_samples", "polyak_lr"),
)
def actor_critic_step_combined(
    rng_key: PRNGKey,
    policy: Policy,
    critics: Critic,
    target_critics: Critic,
    actor_opt: nnx.Optimizer,
    critic_opt: nnx.Optimizer,
    batch: EpisodeBatch,
    *,
    alpha: float,
    entropy_mult: float,
    discount: float,
    num_action_samples: int,
    polyak_lr: float,
) -> None:
    """One SAC update with a shared policy forward via combined grad.

    Computes policy and critic gradients from a single ``_combined_loss``
    forward pass with ``argnums=(0, 1)``. Saves one full GRU scan per
    gradient step vs. ``actor_critic_step`` (which recomputes the policy
    hidden in the actor grad branch). See ``_combined_loss`` for the
    semantic caveat about the actor seeing the pre-update critic.
    """
    target_key, actor_key = random.split(rng_key)

    def _loss(p, c, tc):
        return _combined_loss(
            policy=p,
            critics=c,
            target_critics=tc,
            batch=batch,
            target_key=target_key,
            actor_key=actor_key,
            alpha=alpha,
            entropy_mult=entropy_mult,
            discount=discount,
            num_action_samples=num_action_samples,
        )

    (_, _), (policy_grads, critic_grads) = nnx.value_and_grad(_loss, argnums=(0, 1), has_aux=True)(
        policy, critics, target_critics
    )

    critic_opt.update(critics, critic_grads)
    actor_opt.update(policy, policy_grads)

    t_params = nnx.state(target_critics, nnx.Param)
    o_params = nnx.state(critics, nnx.Param)
    new_params = jax.tree.map(
        lambda o, t: polyak_lr * o + (1.0 - polyak_lr) * t,
        o_params,
        t_params,
    )
    nnx.update(target_critics, new_params)


def actor_critic(
    rng_key: PRNGKey,
    num_time_steps: int,
    init_obs: Array,
    dynamics: Dynamics,
    reward_fn: MDPReward,
    policy: Policy,
    critics: Critic,
    init_policy: Policy,
    target_critics: Critic,
    *,
    alpha: float,
    entropy_mult: float,
    num_epochs: int,
    num_episodes_per_epoch: int,
    num_steps_per_epoch: int,
    num_init_episodes: int,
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
) -> Policy:
    """Full MDP SAC training loop.

    Uses the numpy ``EpisodeReplayBuffer`` (``initialize_buffer``) and the
    combined-grad single step (``actor_critic_step_combined``) in a Python
    loop. See ``_combined_loss`` for the actor-vs-pre-update-critic caveat.
    """
    actor_opt = nnx.Optimizer(policy, optax.adam(actor_lr), wrt=nnx.Param)
    critic_opt = nnx.Optimizer(critics, optax.adam(critic_lr), wrt=nnx.Param)

    rng_key, sub_key = random.split(rng_key)
    buffer, np_rng = initialize_buffer(
        rng_key=sub_key,
        init_policy=init_policy,
        init_obs=init_obs,
        dynamics=dynamics,
        reward_fn=reward_fn,
        num_time_steps=num_time_steps,
        num_episodes=num_init_episodes,
        buffer_size=buffer_size,
        window_length=window_length,
        burn_in_length=burn_in_length,
    )

    for epoch in range(num_epochs):

        if callback is not None:
            callback(epoch)

        rng_key, sub_key = random.split(rng_key)
        episodes = execute_policy(
            rng_key=sub_key,
            policy=policy,
            init_obs=init_obs,
            dynamics=dynamics,
            reward_fn=reward_fn,
            num_episodes=num_episodes_per_epoch,
            num_time_steps=num_time_steps,
        )
        buffer.push(episodes)

        for _ in range(num_steps_per_epoch):
            rng_key, step_key = random.split(rng_key)
            batch = buffer.sample(batch_size, np_rng)
            actor_critic_step_combined(
                rng_key=step_key,
                policy=policy,
                critics=critics,
                target_critics=target_critics,
                actor_opt=actor_opt,
                critic_opt=critic_opt,
                batch=batch,
                alpha=alpha,
                entropy_mult=entropy_mult,
                discount=discount,
                num_action_samples=num_action_samples,
                polyak_lr=polyak_lr,
            )

    if callback is not None:
        callback(epoch)

    return policy


def _actor_critic(
    rng_key: PRNGKey,
    num_time_steps: int,
    init_obs: Array,
    dynamics: Dynamics,
    reward_fn: MDPReward,
    policy: Policy,
    critics: Critic,
    init_policy: Policy,
    target_critics: Critic,
    *,
    alpha: float,
    entropy_mult: float,
    num_epochs: int,
    num_episodes_per_epoch: int,
    num_steps_per_epoch: int,
    num_action_samples: int,
    num_init_episodes: int,
    buffer_size: int,
    batch_size: int,
    discount: float = 0.99,
    actor_lr: float = 3e-4,
    critic_lr: float = 3e-4,
    polyak_lr: float = 0.005,
    window_length: int = 0,
    burn_in_length: int = 0,
    callback: Callable | None = None,
) -> Policy:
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
        num_episodes_per_epoch: int
            Parallel episodes rolled out per epoch.
        num_init_episodes: int
            Parallel episodes collected with ``init_policy`` before
            training.
        num_steps_per_epoch: int
            Gradient updates performed per epoch.
        num_action_samples: int
            Designs drawn per state in the V-estimate and actor loss (M).
        buffer_size: int
            Replay-buffer capacity in episodes.
        batch_size: int
            Windows per gradient step (N).
        alpha: float
            Risk sensitivity. 0 is risk-neutral; negative is risk-averse.
        entropy_mult: float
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
            Optional ``fn(epoch)`` invoked at the start of every epoch and
            once more after the final epoch. Gate any periodic work on the
            ``epoch`` argument inside the callback itself.

    Returns:
        Policy
            The trained online policy.
    """
    actor_opt = nnx.Optimizer(policy, optax.adam(actor_lr), wrt=nnx.Param)
    critic_opt = nnx.Optimizer(critics, optax.adam(critic_lr), wrt=nnx.Param)

    rng_key, sub_key = random.split(rng_key)
    buffer, np_rng = initialize_buffer(
        rng_key=sub_key,
        init_policy=init_policy,
        init_obs=init_obs,
        dynamics=dynamics,
        reward_fn=reward_fn,
        num_time_steps=num_time_steps,
        num_episodes=num_init_episodes,
        buffer_size=buffer_size,
        window_length=window_length,
        burn_in_length=burn_in_length,
    )

    for epoch in range(num_epochs):

        if callback is not None:
            callback(epoch - 1)

        rng_key, sub_key = random.split(rng_key)
        episodes = execute_policy(
            rng_key=sub_key,
            policy=policy,
            init_obs=init_obs,
            dynamics=dynamics,
            reward_fn=reward_fn,
            num_episodes=num_episodes_per_epoch,
            num_time_steps=num_time_steps,
        )
        buffer.push(episodes)

        for _ in range(num_steps_per_epoch):
            rng_key, target_key, actor_key = random.split(rng_key, 3)
            batch = buffer.sample(batch_size, np_rng)

            targets = target_values(
                rng_key=target_key,
                policy=policy,
                target_critics=target_critics,
                batch=batch,
                alpha=alpha,
                entropy_mult=entropy_mult,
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
                entropy_mult=entropy_mult,
                num_action_samples=num_action_samples,
            )
            polyak_update(target_critics, critics, polyak_lr)

    if callback is not None:
        callback(num_epochs)

    return policy
