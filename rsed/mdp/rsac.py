"""
Risk-sensitive soft actor-critic for fully-observed MDPs.
"""

from __future__ import annotations

from functools import partial
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx
from jax import Array, random
from jax.scipy.special import logsumexp

from rsed.mdp.buffer import EpisodeBatch, EpisodeReplayBuffer
from rsed.mdp.critic import RecurrentCriticEnsemble
from rsed.mdp.policy import RecurrentGaussPolicy, UniformPolicy
from rsed.types import MDPEnv, PRNGKey
from rsed.utils import prepend_tree


class Config(NamedTuple):
    """Training hyper-parameters for MDP SAC.

    Fields:
        num_epochs: int
            Number of outer iterations (collect + train).
        num_episodes: int
            Parallel episodes rolled out per epoch.
        num_init_episodes: int
            Parallel episodes collected with ``init_policy`` before training.
        num_gradient_steps: int
            Gradient updates performed per epoch.
        num_action_samples: int
            Designs drawn per state in the V-estimate and actor loss (M).
        buffer_size: int
            Replay-buffer capacity in episodes.
        batch_size: int
            Windows per gradient step (N).
        eta: float
            Risk sensitivity. 0 is risk-neutral; negative is risk-averse.
        alpha: float
            SAC entropy temperature.
        discount: float
            Reward discount factor gamma.
        actor_lr: float
            Adam learning rate for the policy.
        critic_lr: float
            Adam learning rate for the critic ensemble.
        polyak_step: float
            Target-network soft-update step.
        window_length: int
            L, size of the loss-contributing tail of each sample. Pass 0 or
            ``horizon`` for full-episode training.
        burn_in_length: int
            W, size of the encoder warm-up prefix (R2D2-style).
    """

    num_epochs: int
    num_episodes: int
    num_init_episodes: int
    num_gradient_steps: int
    num_action_samples: int
    buffer_size: int
    batch_size: int
    eta: float = 0.0
    alpha: float = 0.2
    discount: float = 0.99
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    polyak_step: float = 0.005
    window_length: int = 0
    burn_in_length: int = 0


def exp_transform(v: Array, eta: float) -> Array:
    """Apply the exponential utility transform.

    Args:
        v: Array
            Input values.
        eta: float
            Risk sensitivity. 0 returns ``v`` unchanged.

    Returns:
        Array
            Transformed values, same shape as ``v``.
    """
    if eta == 0.0:
        return v
    return jnp.expm1(eta * v) / eta


def soft_value(Y: Array, eta: float) -> Array:
    """Sample estimate of the soft value ``V(h)`` from per-sample surrogates.

    Args:
        Y: Array
            Per-sample surrogate values, shape (M, ...).
        eta: float
            Risk sensitivity.

    Returns:
        Array
            Soft value estimate, shape (...).
    """
    M = Y.shape[0]
    if eta == 0.0:
        return jnp.mean(Y, axis=0)
    return (logsumexp(eta * Y, axis=0) - jnp.log(M)) / eta


def collect_episodes(
    rng_key: PRNGKey,
    init_obs: Array,
    dynamics_fn: Callable,
    policy: RecurrentGaussPolicy | UniformPolicy,
    reward_fn: Callable,
    horizon: int,
    num_episodes: int,
) -> dict:
    """Roll out ``num_episodes`` parallel episodes under ``policy``.

    Args:
        rng_key: PRNGKey
            Random key.
        init_obs: Array
            Initial observation, shape (obs_dim,).
        dynamics_fn: Callable
            ``(rng_key, observation, design) -> next_observation``.
        policy: RecurrentGaussPolicy | UniformPolicy
            Sampler used at every step.
        reward_fn: Callable
            ``(observation, design) -> scalar``.
        horizon: int
            Number of transitions per episode (T).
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
        next_obs = jax.vmap(dynamics_fn)(sub_keys, obs, design)
        reward = jax.vmap(reward_fn)(obs, design)
        return (next_carry, next_obs, design), (next_obs, design, reward)

    policy_carry = policy.reset(num_episodes)
    init_obs_batch = jnp.tile(init_obs, (num_episodes, 1))
    init_design = jnp.zeros((num_episodes, policy.dim))

    step_keys = random.split(rng_key, horizon)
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


def _sample_actions_batched(
    policy: RecurrentGaussPolicy,
    hidden: Array,
    rng_key: PRNGKey,
    num_action_samples: int,
) -> tuple[Array, Array]:
    """Sample M reparameterised designs at every batched position.

    Args:
        policy: RecurrentGaussPolicy
            Source of samples.
        hidden: Array
            Hidden states, shape (T, N, hidden_dim).
        rng_key: PRNGKey
            Random key.
        num_action_samples: int
            Number of samples per state (M).

    Returns:
        tuple[Array, Array]
            ``designs`` of shape (M, T, N, design_dim) and ``log_probs``
            of shape (M, T, N).
    """
    dist, _ = policy._dist(hidden)
    return dist.sample_and_log_prob(seed=rng_key, sample_shape=(num_action_samples,))


def compute_targets(
    rng_key: PRNGKey,
    policy: RecurrentGaussPolicy,
    target_critics: RecurrentCriticEnsemble,
    batch: EpisodeBatch,
    *,
    discount: float,
    num_action_samples: int,
    eta: float,
    alpha: float,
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
        eta: float
            Risk sensitivity.
        alpha: float
            SAC entropy temperature.

    Returns:
        Array
            TD targets, shape (T, N).
    """
    h_target_all = target_critics.pathwise_hidden(batch.observations, batch.designs)
    h_actor_all = policy.pathwise_hidden(batch.observations, batch.designs)

    # Transitions t = 0 .. T-1 correspond to batch indices; V_next uses h at t+1.
    h_target_next = h_target_all[1:]  # (T, N, d_h)
    h_actor_next = h_actor_all[1:]  # (T, N, d_h)

    u_next, log_pi_next = _sample_actions_batched(
        policy, h_actor_next, rng_key, num_action_samples
    )  # u_next: (M, T, N, d_u); log_pi_next: (M, T, N)

    q_all_next = target_critics.evaluate_ensemble_batched(h_target_next, u_next)
    # q_all_next: (K, M, T, N)
    q_min_next = jnp.min(q_all_next, axis=0)  # (M, T, N)

    Y_next = q_min_next - alpha * log_pi_next  # (M, T, N)
    V_next = soft_value(Y_next, eta)  # (T, N)

    td = batch.rewards + discount * batch.continuation * V_next
    return exp_transform(td, eta)


def critic_loss(
    critics: RecurrentCriticEnsemble,
    batch: EpisodeBatch,
    targets: Array,
    eta: float,
) -> tuple[Array, Array]:
    """MSE in ``exp_transform``-space between per-head Q and shared targets.

    Args:
        critics: RecurrentCriticEnsemble
            Online critic ensemble.
        batch: EpisodeBatch
            Sampled window.
        targets: Array
            Pre-computed TD targets in ``exp_transform``-space, shape (T, N).
        eta: float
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
    pred = exp_transform(q_all, eta)  # (K, T, N)
    sq = (pred - targets[None, :, :]) ** 2  # (K, T, N)

    loss = _masked_mean(sq, batch.loss_mask)
    return loss, jax.lax.stop_gradient(h_curr)


def actor_loss(
    rng_key: PRNGKey,
    policy: RecurrentGaussPolicy,
    critics: RecurrentCriticEnsemble,
    batch: EpisodeBatch,
    h_crit_sg: Array,
    *,
    num_action_samples: int,
    eta: float,
    alpha: float,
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
        h_crit_sg: Array
            Stop-gradient'd critic hidden states, shape (T, N, hidden_dim).
        num_action_samples: int
            Number of samples per state (M).
        eta: float
            Risk sensitivity.
        alpha: float
            SAC entropy temperature.

    Returns:
        Array
            Scalar actor loss.
    """
    h_actor_all = policy.pathwise_hidden(batch.observations, batch.designs)
    h_actor = h_actor_all[:-1]  # (T, N, d_h)

    u_cur, log_pi_cur = _sample_actions_batched(
        policy, h_actor, rng_key, num_action_samples
    )  # u_cur: (M, T, N, d_u); log_pi_cur: (M, T, N)

    q_all_cur = critics.evaluate_ensemble_batched(h_crit_sg, u_cur)  # (K, M, T, N)
    q_min_cur = jnp.min(q_all_cur, axis=0)  # (M, T, N)

    Y_cur = q_min_cur - alpha * log_pi_cur  # (M, T, N)
    return -_masked_mean(exp_transform(Y_cur, eta), batch.loss_mask)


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


# ---------------------------------------------------------------------------
# One gradient step
# ---------------------------------------------------------------------------


@partial(
    nnx.jit,
    static_argnames=("discount", "polyak_step", "num_action_samples", "eta", "alpha"),
)
def update_step(
    rng_key: PRNGKey,
    policy: RecurrentGaussPolicy,
    critics: RecurrentCriticEnsemble,
    target_critics: RecurrentCriticEnsemble,
    actor_opt: nnx.Optimizer,
    critic_opt: nnx.Optimizer,
    batch: EpisodeBatch,
    *,
    discount: float,
    polyak_step: float,
    num_action_samples: int,
    eta: float,
    alpha: float,
) -> dict:
    """One SAC gradient step.

    Args:
        rng_key: PRNGKey
            Random key for action sampling in the target and actor losses.
        policy: RecurrentGaussPolicy
            Online policy.
        critics: RecurrentCriticEnsemble
            Online critic ensemble.
        target_critics: RecurrentCriticEnsemble
            Target critic ensemble (Polyak-averaged after the step).
        actor_opt: nnx.Optimizer
            Optimiser wrapping the policy.
        critic_opt: nnx.Optimizer
            Optimiser wrapping the critic ensemble.
        batch: EpisodeBatch
            Sampled window.
        discount: float
            Reward discount factor gamma.
        polyak_step: float
            Target-network soft-update step.
        num_action_samples: int
            Number of samples per state (M).
        eta: float
            Risk sensitivity.
        alpha: float
            SAC entropy temperature.

    Returns:
        dict
            Metrics dict with ``critic_loss`` and ``actor_loss`` entries.
    """
    target_key, actor_key = random.split(rng_key)

    targets = jax.lax.stop_gradient(
        compute_targets(
            rng_key=target_key,
            policy=policy,
            target_critics=target_critics,
            batch=batch,
            discount=discount,
            num_action_samples=num_action_samples,
            eta=eta,
            alpha=alpha,
        )
    )

    def _critic_loss(c):
        return critic_loss(c, batch, targets, eta)

    (c_loss, h_crit_sg), c_grads = nnx.value_and_grad(_critic_loss, has_aux=True)(critics)
    critic_opt.update(critics, c_grads)

    def _actor_loss(p, c):
        return actor_loss(
            rng_key=actor_key,
            policy=p,
            critics=c,
            batch=batch,
            h_crit_sg=h_crit_sg,
            num_action_samples=num_action_samples,
            eta=eta,
            alpha=alpha,
        )

    a_loss, a_grads = nnx.value_and_grad(_actor_loss, argnums=0)(policy, critics)
    actor_opt.update(policy, a_grads)

    polyak_update(target_critics, critics, polyak_step)

    return {
        "critic_loss": c_loss,
        "actor_loss": a_loss,
    }


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------


def _default_callback(epoch: int, metrics: dict) -> None:
    print(f"epoch {epoch + 1:3d} | return={float(metrics['episode_return']):+.2f}")


def actor_critic(
    rng_key: PRNGKey,
    env: MDPEnv,
    policy: RecurrentGaussPolicy,
    init_policy: UniformPolicy,
    critics: RecurrentCriticEnsemble,
    target_critics: RecurrentCriticEnsemble,
    config: Config,
    callback: Callable | None = None,
) -> tuple[RecurrentGaussPolicy, RecurrentCriticEnsemble, RecurrentCriticEnsemble]:
    """Full MDP SAC training loop.

    Policy and critics must be pre-constructed by the caller;
    ``target_critics`` should be an independent copy of ``critics`` (e.g.
    ``nnx.clone(critics)``).

    Args:
        rng_key: PRNGKey
            Random key.
        env: MDPEnv
            Environment to train on.
        policy: RecurrentGaussPolicy
            Online policy, mutated in place.
        init_policy: UniformPolicy
            Warm-start sampler used before any learned episodes are added.
        critics: RecurrentCriticEnsemble
            Online critic ensemble, mutated in place.
        target_critics: RecurrentCriticEnsemble
            Target critic ensemble, Polyak-averaged from ``critics``.
        config: Config
            Training hyper-parameters.
        callback: Callable | None
            Optional ``(epoch, metrics)`` callback. Defaults to a simple
            print.

    Returns:
        tuple[RecurrentGaussPolicy, RecurrentCriticEnsemble, RecurrentCriticEnsemble]
            ``(policy, critics, target_critics)`` after training.
    """
    actor_opt = nnx.Optimizer(policy, optax.adam(config.actor_lr), wrt=nnx.Param)
    critic_opt = nnx.Optimizer(critics, optax.adam(config.critic_lr), wrt=nnx.Param)

    buffer = EpisodeReplayBuffer(
        capacity=config.buffer_size,
        horizon=env.horizon,
        obs_dim=env.obs_dim,
        design_dim=env.design_dim,
        window_length=config.window_length,
        burn_in_length=config.burn_in_length,
    )

    rng_key, np_sub = random.split(rng_key)
    np_rng = np.random.default_rng(int(random.randint(np_sub, (), 0, 2**31 - 1)))

    rng_key, sub_key = random.split(rng_key)
    init_episodes = collect_episodes(
        rng_key=sub_key,
        init_obs=env.init_obs,
        dynamics_fn=env.dynamics_fn,
        policy=init_policy,
        reward_fn=env.reward_fn,
        horizon=env.horizon,
        num_episodes=config.num_init_episodes,
    )
    buffer.push(init_episodes)

    cb = callback if callback is not None else _default_callback

    for epoch in range(config.num_epochs):
        rng_key, sub_key = random.split(rng_key)
        episodes = collect_episodes(
            rng_key=sub_key,
            init_obs=env.init_obs,
            dynamics_fn=env.dynamics_fn,
            policy=policy,
            reward_fn=env.reward_fn,
            horizon=env.horizon,
            num_episodes=config.num_episodes,
        )
        buffer.push(episodes)

        episode_return = float(jnp.mean(jnp.sum(episodes["rewards"], axis=1)))

        for _ in range(config.num_gradient_steps):
            rng_key, sub_key = random.split(rng_key)
            batch = buffer.sample(config.batch_size, np_rng)
            update_step(
                rng_key=sub_key,
                policy=policy,
                critics=critics,
                target_critics=target_critics,
                actor_opt=actor_opt,
                critic_opt=critic_opt,
                batch=batch,
                discount=config.discount,
                polyak_step=config.polyak_step,
                num_action_samples=config.num_action_samples,
                eta=config.eta,
                alpha=config.alpha,
            )

        cb(epoch, {"episode_return": episode_return})

    return policy, critics, target_critics
