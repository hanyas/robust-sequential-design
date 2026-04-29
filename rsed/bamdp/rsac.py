"""
Risk-sensitive soft actor-critic for the BA-MDP.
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

from rsed.buffer import HistoryBatch, HistoryBuffer
from rsed.buffer_belief import BeliefEpisodeBatch, BeliefEpisodeReplayBuffer
from rsed.critic import BeliefCriticEnsemble, Critic
from rsed.policy import BeliefGaussPolicy, Policy, PooledGaussPolicy
from rsed.types import BAMDPReward, BeliefDynamics, PRNGKey
from rsed.utils import append_tree, prepend_tree


def _policy_pathwise_hidden(policy: Policy, batch: HistoryBatch | BeliefEpisodeBatch) -> Array:
    """Run the policy's history encoder over a sampled batch.

    Belief policies consume per-step beliefs and observations; recurrent and
    set policies consume per-step observations and previous designs.

    Args:
        policy: Policy
            Policy whose history encoder is invoked.
        batch: HistoryBatch | BeliefEpisodeBatch
            Sampled trajectory window.

    Returns:
        Array
            Per-step hidden states, shape ``(T+1, N, hidden_dim)``.
    """
    if isinstance(policy, BeliefGaussPolicy):
        return policy.pathwise_hidden(batch.beliefs, batch.observations)
    return policy.pathwise_hidden(batch.observations, batch.designs)


def _critic_pathwise_hidden(critics: Critic, batch: HistoryBatch | BeliefEpisodeBatch) -> Array:
    """Run the critic's history encoder over a sampled batch.

    Args:
        critics: Critic
            Critic ensemble whose shared encoder is invoked.
        batch: HistoryBatch | BeliefEpisodeBatch
            Sampled trajectory window.

    Returns:
        Array
            Per-step hidden states, shape ``(T+1, N, hidden_dim)``.
    """
    if isinstance(critics, BeliefCriticEnsemble):
        return critics.pathwise_hidden(batch.beliefs, batch.observations)
    return critics.pathwise_hidden(batch.observations, batch.designs)


def exp_transform(v: Array, risk_param: float) -> Array:
    """Apply the exponential utility transform T_eta.

    Args:
        v: Array
            Input values.
        risk_param: float
            Risk parameter (risk_param = (alpha - 1) / alpha). 0 returns
            ``v`` unchanged.

    Returns:
        Array
            Transformed values, same shape as ``v``.
    """
    if risk_param == 0.0:
        return v
    return jnp.expm1(risk_param * v) / risk_param


def soft_value(Y: Array, risk_param: float) -> Array:
    """Sample estimate of the soft value ``V(h)`` from per-sample surrogates.

    Args:
        Y: Array
            Per-sample surrogate values, shape (M, ...).
        risk_param: float
            Risk parameter.

    Returns:
        Array
            Soft value estimate, shape (...).
    """
    M = Y.shape[0]
    if risk_param == 0.0:
        return jnp.mean(Y, axis=0)
    return (logsumexp(risk_param * Y, axis=0) - jnp.log(M)) / risk_param


@partial(
    nnx.jit,
    static_argnames=(
        "reward_fn",
        "num_time_steps",
        "num_episodes",
        "stochastic",
    ),
)
def execute_policy(
    rng_key: PRNGKey,
    policy: Policy,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    alpha: float,
    num_time_steps: int,
    num_episodes: int,
    stochastic: bool = True,
) -> dict:
    """Roll out ``num_episodes`` parallel BA-MDP episodes under ``policy``.

    Each episode carries an inner SMC belief cloud. The per-step reward is
    the robust one-step log-potential rho_t = log Psi_t computed by
    ``reward_fn`` from the current belief.

    Args:
        rng_key: PRNGKey
            Random key.
        policy: Policy
            Sampler used at every step.
        dynamics: BeliefDynamics
            Belief-conditioned transition providing ``sample`` /
            ``init_belief`` / ``update_belief``.
        reward_fn: BAMDPReward
            ``reward_fn(alpha, next_obs, belief, obs, design) -> reward``.
        alpha: float
            Robustness parameter threaded into ``dynamics`` and ``reward_fn``.
        num_time_steps: int
            Number of time steps per episode.
        num_episodes: int
            Number of parallel episodes (N).

    Returns:
        dict
            ``observations`` of shape (N, T+1, obs_dim),
            ``designs`` of shape (N, T+1, design_dim), and
            ``rewards`` of shape (N, T) containing per-step log-potentials.
    """

    def step_fn(carry, inputs):
        policy_carry, obs, prev_design, belief, obs_cache, design_cache = carry
        step_key, t = inputs

        policy_key, dynamics_key, belief_key = random.split(step_key, 3)

        time_index = t + 1
        if isinstance(policy, BeliefGaussPolicy):
            next_policy_carry, design_sample, design_mean = policy.sample(policy_key, belief, obs)
        elif isinstance(policy, PooledGaussPolicy):
            mask = (jnp.arange(design_cache.shape[-2]) < t).astype(design_cache.dtype)
            next_policy_carry, design_sample, design_mean = policy.sample(
                policy_key, obs_cache, design_cache, mask
            )
        else:
            next_policy_carry, design_sample, design_mean = policy.sample(policy_key, policy_carry, obs, prev_design)
        design = jnp.where(stochastic, design_sample, design_mean)

        dyn_keys = random.split(dynamics_key, num_episodes)
        next_obs = dynamics.sample(dyn_keys, alpha, belief, obs, design)
        reward = reward_fn(alpha, next_obs, belief, obs, design)

        next_obs_cache = obs_cache.at[:, time_index].set(next_obs)
        next_design_cache = design_cache.at[:, t].set(design)

        belief_keys = random.split(belief_key, num_episodes)
        next_belief = dynamics.update_belief(belief_keys, alpha, belief, next_obs_cache, next_design_cache, time_index)

        next_carry = (
            next_policy_carry,
            next_obs,
            design,
            next_belief,
            next_obs_cache,
            next_design_cache,
        )
        return next_carry, (design, reward, belief)

    design_dim = policy.dim

    rng_key, belief_subkey, init_subkey = random.split(rng_key, 3)
    belief_keys = random.split(belief_subkey, num_episodes)
    beliefs = jax.vmap(dynamics.init_belief)(belief_keys)

    init_keys = random.split(init_subkey, num_episodes)
    init_obs = jax.vmap(dynamics.likelihood.init)(init_keys)
    obs_dim = init_obs.shape[-1]
    init_design = jnp.zeros((num_episodes, design_dim))
    init_carry = policy.reset(num_episodes)

    design_cache = jnp.zeros((num_episodes, num_time_steps, design_dim))
    obs_cache = jnp.zeros((num_episodes, num_time_steps + 1, obs_dim))
    obs_cache = obs_cache.at[:, 0].set(init_obs)

    step_keys = random.split(rng_key, num_time_steps)
    time_indices = jnp.arange(num_time_steps, dtype=jnp.int32)

    (_, _, _, final_belief, final_obs_cache, _), (all_designs, all_rewards, all_beliefs) = jax.lax.scan(
        f=step_fn,
        init=(init_carry, init_obs, init_design, beliefs, obs_cache, design_cache),
        xs=(step_keys, time_indices),
    )

    designs = prepend_tree(init_design, all_designs)
    beliefs_full = append_tree(all_beliefs, final_belief)

    return {
        "observations": final_obs_cache,
        "designs": jnp.swapaxes(designs, 0, 1),
        "rewards": jnp.swapaxes(all_rewards, 0, 1),
        "beliefs": jax.tree.map(lambda x: jnp.swapaxes(x, 0, 1), beliefs_full),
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
    static_argnames=("discount", "num_action_samples", "eta_alpha", "entropy_mult"),
)
def evaluate_target(
    rng_key: PRNGKey,
    policy: Policy,
    target: Critic,
    batch: HistoryBatch,
    *,
    eta_alpha: float,
    entropy_mult: float,
    discount: float,
    num_action_samples: int,
) -> Array:
    """Risk-sensitive TD values in ``exp_transform``-space, per transition.

    Args:
        rng_key: PRNGKey
            Random key for action sampling.
        policy: Policy
            Current policy, used to sample next-state actions.
        target: Critic
            Target critic ensemble providing the bootstrap Q-values.
        batch: HistoryBatch
            Sampled window. ``batch.rewards`` holds per-step robust info-gain increments g_t^alpha.
        discount: float
            Reward discount factor gamma.
        num_action_samples: int
            Number of fresh samples per state (M).
        eta_alpha: float
            Risk parameter.
        entropy_mult: float
            SAC entropy coefficient.

    Returns:
        Array
            TD values, shape (T, N).
    """
    h_target_all = _critic_pathwise_hidden(target, batch)
    h_actor_all = _policy_pathwise_hidden(policy, batch)

    h_target_next = h_target_all[1:]
    h_actor_next = h_actor_all[1:]

    dist, _ = policy._dist(h_actor_next)
    u_next, log_pi_next = dist.sample_and_log_prob(seed=rng_key, sample_shape=(num_action_samples,))

    q_all_next = target.evaluate_ensemble_batched(h_target_next, u_next)
    q_min_next = jnp.min(q_all_next, axis=0)

    Y_next = q_min_next - entropy_mult * log_pi_next
    V_next = soft_value(Y_next, eta_alpha)

    td = batch.rewards + discount * batch.continuation * V_next
    return exp_transform(td, eta_alpha)


def critic_loss(
    critics: Critic,
    batch: HistoryBatch,
    values: Array,
    eta_alpha: float,
) -> tuple[Array, Array]:
    """MSE in ``exp_transform``-space between per-head Q and shared values.

    Args:
        critics: Critic
            Online critic ensemble.
        batch: HistoryBatch
            Sampled window.
        values: Array
            Pre-computed TD values in ``exp_transform``-space, shape (T, N).
        eta_alpha: float
            Risk parameter.

    Returns:
        tuple[Array, Array]
            ``(loss, stop_gradient(h_curr))``. The hidden states have
            shape (T, N, hidden_dim).
    """
    h_all = _critic_pathwise_hidden(critics, batch)
    h_curr = h_all[:-1]
    designs_curr = batch.designs[1:]

    q_all = critics.evaluate_ensemble(h_curr, designs_curr)
    pred = exp_transform(q_all, eta_alpha)
    sq = (pred - values[None, :, :]) ** 2

    loss = _masked_mean(sq, batch.loss_mask)
    return loss, jax.lax.stop_gradient(h_curr)


def actor_loss(
    rng_key: PRNGKey,
    policy: Policy,
    critics: Critic,
    batch: HistoryBatch,
    hidden: Array,
    *,
    eta_alpha: float,
    entropy_mult: float,
    num_action_samples: int,
) -> Array:
    """Risk-sensitive SAC actor loss.

    Args:
        rng_key: PRNGKey
            Random key for action sampling.
        policy: Policy
            Policy whose parameters receive the gradient.
        critics: Critic
            Online critic ensemble (evaluated, not updated here).
        batch: HistoryBatch
            Sampled window.
        hidden: Array
            Stop-gradient'd critic hidden states, shape (T, N, hidden_dim).
        num_action_samples: int
            Number of samples per state (M).
        eta_alpha: float
            Risk parameter.
        entropy_mult: float
            SAC entropy coefficient.

    Returns:
        Array
            Scalar actor loss.
    """
    h_actor_all = _policy_pathwise_hidden(policy, batch)
    h_actor = h_actor_all[:-1]

    dist, _ = policy._dist(h_actor)
    u_cur, log_pi_cur = dist.sample_and_log_prob(seed=rng_key, sample_shape=(num_action_samples,))

    q_all_cur = critics.evaluate_ensemble_batched(hidden, u_cur)
    q_min_cur = jnp.min(q_all_cur, axis=0)

    Y_cur = q_min_cur - entropy_mult * log_pi_cur
    return -_masked_mean(exp_transform(Y_cur, eta_alpha), batch.loss_mask)


@partial(nnx.jit, static_argnames=("step",))
def update_target(
    target: Critic,
    online: Critic,
    step: float,
) -> None:
    """In-place Polyak averaging of the target critic.

    Args:
        target: Critic
            Target ensemble, mutated in place.
        online: Critic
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
    policy: Policy,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    alpha: float,
    num_time_steps: int,
    *,
    buffer_size: int,
    num_episodes: int,
    window_length: int = 0,
    burn_in_length: int = 0,
) -> tuple[HistoryBuffer | BeliefEpisodeReplayBuffer, np.random.Generator]:
    """Create a replay buffer and warm-fill it with ``init_policy`` rollouts.

    The buffer type is chosen by the training-policy type. A
    ``BeliefGaussPolicy`` allocates a ``BeliefEpisodeReplayBuffer`` that
    additionally stores per-step belief clouds; everything else uses the
    plain ``HistoryBuffer``.

    Args:
        rng_key: PRNGKey
            Random key. Consumed for both the warm-start rollout and the
            numpy generator used by the buffer's sampling.
        init_policy: Policy
            Sampler used for the warm-start rollout.
        policy: Policy
            Training policy. Only its type is inspected, to choose the
            buffer variant.
        dynamics: BeliefDynamics
            Belief-conditioned transition object.
        reward_fn: BAMDPReward
            ``reward_fn(alpha, next_obs, belief, obs, design) -> reward``.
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
        tuple[HistoryBuffer | BeliefEpisodeReplayBuffer, np.random.Generator]
            Warm-filled buffer and a numpy Generator used by the buffer's
            sampling routine.
    """
    if isinstance(policy, BeliefGaussPolicy):
        rng_key, template_key = random.split(rng_key)
        belief_template = dynamics.init_belief(template_key)
        buffer = BeliefEpisodeReplayBuffer(
            capacity=buffer_size,
            num_time_steps=num_time_steps,
            obs_dim=dynamics.obs_dim,
            design_dim=dynamics.design_dim,
            belief_template=belief_template,
            window_length=window_length,
            burn_in_length=burn_in_length,
        )
    else:
        buffer = HistoryBuffer(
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
        dynamics=dynamics,
        reward_fn=reward_fn,
        alpha=alpha,
        num_time_steps=num_time_steps,
        num_episodes=num_episodes,
    )
    buffer.push(init_episodes)
    return buffer, np_rng


@partial(nnx.jit, static_argnames=("eta_alpha",))
def update_critic(
    critics: Critic,
    critic_opt: nnx.Optimizer,
    batch: HistoryBatch,
    values: Array,
    *,
    eta_alpha: float,
) -> tuple[Array, Array]:
    """One critic gradient step.

    Args:
        critics: Critic
            Online critic ensemble, mutated in place.
        critic_opt: nnx.Optimizer
            Optimiser wrapping ``critics``.
        batch: HistoryBatch
            Sampled window.
        values: Array
            Pre-computed TD values, shape (T, N).
        eta_alpha: float
            Risk parameter.

    Returns:
        tuple[Array, Array]
            ``(loss, h_crit_sg)``.
    """

    def _loss(c):
        return critic_loss(c, batch, values, eta_alpha)

    (loss, hidden), grads = nnx.value_and_grad(_loss, has_aux=True)(critics)
    critic_opt.update(critics, grads)
    return loss, hidden


@partial(nnx.jit, static_argnames=("num_action_samples", "risk_param", "entropy_mult"))
def update_policy(
    rng_key: PRNGKey,
    policy: Policy,
    actor_opt: nnx.Optimizer,
    critics: Critic,
    batch: HistoryBatch,
    hidden: Array,
    *,
    risk_param: float,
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
        batch: HistoryBatch
            Sampled window.
        hidden: Array
            Stop-gradient'd critic hidden states from ``update_critic``.
        num_action_samples: int
            Number of samples per state (M).
        eta_alpha: float
            Risk parameter.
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
            risk_param=risk_param,
            entropy_mult=entropy_mult,
            num_action_samples=num_action_samples,
        )

    loss, grads = nnx.value_and_grad(_loss, argnums=0)(policy, critics)
    actor_opt.update(policy, grads)
    return loss


def _detach_module(m):
    """Return a copy of ``m`` whose ``Param`` leaves are ``stop_gradient``'d.

    Used to block gradients from flowing into a module's parameters while
    keeping grads through any traced tensors passed in as arguments
    (notably reparameterised policy samples).
    """
    graphdef, params, rest = nnx.split(m, nnx.Param, ...)
    params = jax.tree.map(jax.lax.stop_gradient, params)
    return nnx.merge(graphdef, params, rest)


def _combined_loss(
    policy: Policy,
    critics: Critic,
    target: Critic,
    batch: HistoryBatch,
    target_key: PRNGKey,
    actor_key: PRNGKey,
    risk_param: float,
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
    h_actor_all = _policy_pathwise_hidden(policy, batch)
    h_crit_all = _critic_pathwise_hidden(critics, batch)
    h_target_all = _critic_pathwise_hidden(target, batch)

    h_actor_next_sg = jax.lax.stop_gradient(h_actor_all[1:])
    dist_next, _ = policy._dist(h_actor_next_sg)
    u_next, log_pi_next = dist_next.sample_and_log_prob(seed=target_key, sample_shape=(num_action_samples,))
    u_next_sg = jax.lax.stop_gradient(u_next)
    log_pi_next_sg = jax.lax.stop_gradient(log_pi_next)
    q_all_next = target.evaluate_ensemble_batched(h_target_all[1:], u_next_sg)
    q_min_next = jnp.min(q_all_next, axis=0)
    Y_next = q_min_next - entropy_mult * log_pi_next_sg
    V_next = soft_value(Y_next, risk_param)
    td = batch.rewards + discount * batch.continuation * V_next
    values = jax.lax.stop_gradient(exp_transform(td, risk_param))

    h_curr = h_crit_all[:-1]
    designs_curr = batch.designs[1:]
    q_all = critics.evaluate_ensemble(h_curr, designs_curr)
    pred = exp_transform(q_all, risk_param)
    sq = (pred - values[None, :, :]) ** 2
    critic_loss_val = _masked_mean(sq, batch.loss_mask)

    critics_det = _detach_module(critics)
    h_actor = h_actor_all[:-1]
    dist, _ = policy._dist(h_actor)
    u_cur, log_pi_cur = dist.sample_and_log_prob(seed=actor_key, sample_shape=(num_action_samples,))
    h_crit_sg = jax.lax.stop_gradient(h_crit_all[:-1])
    q_all_cur = critics_det.evaluate_ensemble_batched(h_crit_sg, u_cur)
    q_min_cur = jnp.min(q_all_cur, axis=0)
    Y_cur = q_min_cur - entropy_mult * log_pi_cur
    actor_loss_val = -_masked_mean(exp_transform(Y_cur, risk_param), batch.loss_mask)

    total = critic_loss_val + actor_loss_val
    return total, (critic_loss_val, actor_loss_val)


@partial(
    nnx.jit,
    static_argnames=("risk_param", "entropy_mult", "discount", "num_action_samples", "polyak_lr"),
)
def actor_critic_step_combined(
    rng_key: PRNGKey,
    policy: Policy,
    critics: Critic,
    target: Critic,
    actor_opt: nnx.Optimizer,
    critic_opt: nnx.Optimizer,
    batch: HistoryBatch,
    *,
    risk_param: float,
    entropy_mult: float,
    discount: float,
    num_action_samples: int,
    polyak_lr: float,
) -> None:
    """One SAC update with a shared policy forward via combined grad.

    Computes policy and critic gradients from a single ``_combined_loss``
    forward pass with ``argnums=(0, 1)``. Saves one full GRU scan per
    gradient step vs. the sequential ``_actor_critic`` (which recomputes the
    policy hidden in the actor grad branch). See ``_combined_loss`` for the
    semantic caveat about the actor seeing the pre-update critic.
    """
    target_key, actor_key = random.split(rng_key)

    def _loss(p, c, tc):
        return _combined_loss(
            policy=p,
            critics=c,
            target=tc,
            batch=batch,
            target_key=target_key,
            actor_key=actor_key,
            risk_param=risk_param,
            entropy_mult=entropy_mult,
            discount=discount,
            num_action_samples=num_action_samples,
        )

    (_, _), (policy_grads, critic_grads) = nnx.value_and_grad(_loss, argnums=(0, 1), has_aux=True)(
        policy, critics, target
    )

    critic_opt.update(critics, critic_grads)
    actor_opt.update(policy, policy_grads)

    t_params = nnx.state(target, nnx.Param)
    o_params = nnx.state(critics, nnx.Param)
    new_params = jax.tree.map(
        lambda o, t: polyak_lr * o + (1.0 - polyak_lr) * t,
        o_params,
        t_params,
    )
    nnx.update(target, new_params)


def actor_critic(
    rng_key: PRNGKey,
    num_time_steps: int,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    policy: Policy,
    critics: Critic,
    init_policy: Policy,
    target: Critic,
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
    """Full BA-MDP risk-sensitive SAC training loop.

    Uses the numpy ``HistoryBuffer`` (``initialize_buffer``) and the
    combined-grad single step (``actor_critic_step_combined``) in a Python
    loop. See ``_combined_loss`` for the actor-vs-pre-update-critic caveat.
    """
    if isinstance(policy, (PooledGaussPolicy, BeliefGaussPolicy)):
        if window_length not in (0, num_time_steps) or burn_in_length != 0:
            raise ValueError(
                "Set and belief policies require full-episode windowing: "
                "window_length in (0, num_time_steps) and burn_in_length=0."
            )

    risk_param = (alpha - 1.0) / alpha

    actor_opt = nnx.Optimizer(policy, optax.adam(actor_lr), wrt=nnx.Param)
    critic_opt = nnx.Optimizer(critics, optax.adam(critic_lr), wrt=nnx.Param)

    rng_key, sub_key = random.split(rng_key)
    buffer, np_rng = initialize_buffer(
        rng_key=sub_key,
        init_policy=init_policy,
        policy=policy,
        dynamics=dynamics,
        reward_fn=reward_fn,
        alpha=alpha,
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
            dynamics=dynamics,
            reward_fn=reward_fn,
            alpha=alpha,
            num_time_steps=num_time_steps,
            num_episodes=num_episodes_per_epoch,
        )
        buffer.push(episodes)

        for _ in range(num_steps_per_epoch):
            rng_key, step_key = random.split(rng_key)
            batch = buffer.sample(batch_size, np_rng)
            actor_critic_step_combined(
                rng_key=step_key,
                policy=policy,
                critics=critics,
                target=target,
                actor_opt=actor_opt,
                critic_opt=critic_opt,
                batch=batch,
                risk_param=risk_param,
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
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    policy: Policy,
    critics: Critic,
    init_policy: Policy,
    target: Critic,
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
    """Full BA-MDP risk-sensitive SAC training loop.

    The body reads linearly:

    - ``initialize_buffer`` creates the replay buffer and warm-fills it with
      ``init_policy`` rollouts, each carrying its own inner SMC belief.
    - Each epoch: roll out under the current ``policy`` (with inner belief
      propagation), push into the buffer, then for each gradient step do
      ``evaluate_target`` → ``update_critic`` → ``update_policy`` →
      ``update_target``.

    Policy and critics must be pre-constructed by the caller;
    ``target`` should be an independent copy of ``critics`` (e.g.
    ``nnx.clone(critics)``).

    Args:
        rng_key: PRNGKey
            Random key.
        env: BAMDP
            Environment to train on.
        init_policy: Policy
            Warm-start sampler used before any learned episodes are added.
        policy: Policy
            Online policy, mutated in place.
        critics: Critic
            Online critic ensemble, mutated in place.
        target: Critic
            Target critic ensemble, Polyak-averaged from ``critics``.
        alpha: float
            Sibson robustness parameter in (0, 1]. Internally converted to
            ``eta_alpha = (alpha - 1) / alpha``; ``alpha = 1`` recovers the
            risk-neutral case.
        entropy_mult: float
            SAC entropy coefficient.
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
    if isinstance(policy, (PooledGaussPolicy, BeliefGaussPolicy)):
        if window_length not in (0, num_time_steps) or burn_in_length != 0:
            raise ValueError(
                "Set and belief policies require full-episode windowing: "
                "window_length in (0, num_time_steps) and burn_in_length=0."
            )

    risk_param = (alpha - 1.0) / alpha

    actor_opt = nnx.Optimizer(policy, optax.adam(actor_lr), wrt=nnx.Param)
    critic_opt = nnx.Optimizer(critics, optax.adam(critic_lr), wrt=nnx.Param)

    rng_key, sub_key = random.split(rng_key)
    buffer, np_rng = initialize_buffer(
        rng_key=sub_key,
        init_policy=init_policy,
        policy=policy,
        dynamics=dynamics,
        reward_fn=reward_fn,
        alpha=alpha,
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
            dynamics=dynamics,
            reward_fn=reward_fn,
            alpha=alpha,
            num_time_steps=num_time_steps,
            num_episodes=num_episodes_per_epoch,
        )
        buffer.push(episodes)

        for _ in range(num_steps_per_epoch):
            rng_key, target_key, actor_key = random.split(rng_key, 3)
            batch = buffer.sample(batch_size, np_rng)

            values = evaluate_target(
                rng_key=target_key,
                policy=policy,
                target=target,
                batch=batch,
                risk_param=risk_param,
                entropy_mult=entropy_mult,
                discount=discount,
                num_action_samples=num_action_samples,
            )
            _, hidden = update_critic(
                critics=critics,
                critic_opt=critic_opt,
                batch=batch,
                values=values,
                risk_param=risk_param,
            )
            update_policy(
                rng_key=actor_key,
                policy=policy,
                actor_opt=actor_opt,
                critics=critics,
                batch=batch,
                hidden=hidden,
                risk_param=risk_param,
                entropy_mult=entropy_mult,
                num_action_samples=num_action_samples,
            )
            update_target(target, critics, polyak_lr)

    if callback is not None:
        callback(num_epochs)

    return policy
