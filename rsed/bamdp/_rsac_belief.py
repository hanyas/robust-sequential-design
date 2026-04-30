"""
Risk-sensitive soft policy-critic on the BA-MDP, belief-conditioned variant
with per-step off-policy SAC cadence.

Each env step is followed by ``num_grad_steps_per_env_step`` gradient
updates on a freshly sampled batch from a transition-flat replay buffer.
The "state" of the underlying MDP is ``(belief, observation)``: networks
see one decision time at a time, with no history dimension.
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

from rsed.buffer import BeliefBatch, BeliefBuffer
from rsed.critic import BeliefCriticEnsemble
from rsed.policy import BeliefGaussPolicy
from rsed.policy.arch import EntropyMult
from rsed.types import BAMDPReward, BeliefDynamics, PRNGKey
from rsed.utils import prepend_tree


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


@partial(
    nnx.jit,
    static_argnames=("reward_fn", "alpha", "num_sim_envs", "num_time_steps", "stochastic"),
)
def _env_step(
    rng_key: PRNGKey,
    policy: BeliefGaussPolicy,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    alpha: float,
    belief,
    obs: Array,
    obs_cache: Array,
    design_cache: Array,
    t: Array,
    num_sim_envs: int,
    num_time_steps: int,
    stochastic: bool = True,
) -> tuple:
    """One env step across ``num_sim_envs`` parallel envs.

    Returns the post-step belief / observation, the per-env design /
    reward / terminal flag, and the updated obs / design caches that
    feed the next call's ``dynamics.update_belief``.
    """
    policy_key, dyn_key, belief_key = random.split(rng_key, 3)
    time_index = t + 1

    _, design_sample, design_mean = policy.sample(
        rng_key=policy_key, belief=belief, observation=obs
    )
    design = jnp.where(stochastic, design_sample, design_mean)

    dyn_keys = random.split(dyn_key, num_sim_envs)
    next_obs = dynamics.sample(
        rng_key=dyn_keys, alpha=alpha, belief=belief, observation=obs, design=design
    )
    reward = reward_fn(
        alpha=alpha,
        next_observation=next_obs,
        belief=belief,
        observation=obs,
        design=design,
    )

    next_obs_cache = obs_cache.at[:, time_index].set(next_obs)
    next_design_cache = design_cache.at[:, t].set(design)

    belief_keys = random.split(belief_key, num_sim_envs)
    next_belief = dynamics.update_belief(
        rng_key=belief_keys,
        alpha=alpha,
        belief=belief,
        observations=next_obs_cache,
        designs=next_design_cache,
        time_index=time_index,
    )

    terminal = jnp.broadcast_to(
        (time_index == num_time_steps).astype(jnp.float32),
        (num_sim_envs,),
    )
    return next_belief, next_obs, design, reward, terminal, next_obs_cache, next_design_cache


@partial(
    nnx.jit,
    static_argnames=("reward_fn", "alpha", "num_time_steps", "num_episodes", "stochastic"),
)
def execute_policy(
    rng_key: PRNGKey,
    policy: BeliefGaussPolicy,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    alpha: float,
    num_time_steps: int,
    num_episodes: int,
    stochastic: bool = False,
) -> dict:
    """Eval-only rollout — no buffer, no gradient updates.

    Returns ``observations`` / ``designs`` / ``rewards``
    in the (N, T+1, *) / (N, T+1, *) / (N, T) layout shared by the rest
    of the package.

    Args:
        rng_key: PRNGKey
            Random key.
        policy: BeliefGaussPolicy
            Belief-conditioned Gaussian policy.
        dynamics: BeliefDynamics
            Belief-conditioned transition.
        reward_fn: BAMDPReward
            ``reward_fn(alpha, next_obs, belief, obs, design) -> reward``.
        alpha: float
            Sibson robustness parameter.
        num_time_steps: int
            Episode horizon T.
        num_episodes: int
            Number of parallel episodes (N).
        stochastic: bool
            If True, sample from the policy; otherwise use the mean.

    Returns:
        dict
            ``observations`` of shape ``(N, T+1, obs_dim)``,
            ``designs`` of shape ``(N, T+1, design_dim)``,
            ``rewards`` of shape ``(N, T)``.
    """

    def step_fn(carry, inputs):
        obs, prev_design, belief, obs_cache, design_cache = carry
        step_key, t = inputs
        policy_key, dyn_key, belief_key = random.split(step_key, 3)
        time_index = t + 1

        _, design_sample, design_mean = policy.sample(
            rng_key=policy_key, belief=belief, observation=obs
        )
        design = jnp.where(stochastic, design_sample, design_mean)

        dyn_keys = random.split(dyn_key, num_episodes)
        next_obs = dynamics.sample(
            rng_key=dyn_keys, alpha=alpha, belief=belief, observation=obs, design=design
        )
        reward = reward_fn(
            alpha=alpha,
            next_observation=next_obs,
            belief=belief,
            observation=obs,
            design=design,
        )

        next_obs_cache = obs_cache.at[:, time_index].set(next_obs)
        next_design_cache = design_cache.at[:, t].set(design)

        belief_keys = random.split(belief_key, num_episodes)
        next_belief = dynamics.update_belief(
            rng_key=belief_keys,
            alpha=alpha,
            belief=belief,
            observations=next_obs_cache,
            designs=next_design_cache,
            time_index=time_index,
        )
        next_carry = (next_obs, design, next_belief, next_obs_cache, next_design_cache)
        return next_carry, (design, reward)

    design_dim = policy.dim
    rng_key, belief_subkey, init_subkey = random.split(rng_key, 3)
    belief_keys = random.split(belief_subkey, num_episodes)
    beliefs = jax.vmap(dynamics.init_belief)(belief_keys)
    init_keys = random.split(init_subkey, num_episodes)
    init_obs = jax.vmap(dynamics.likelihood.init)(init_keys)
    obs_dim = init_obs.shape[-1]
    init_design = jnp.zeros((num_episodes, design_dim))

    design_cache = jnp.zeros((num_episodes, num_time_steps, design_dim))
    obs_cache = jnp.zeros((num_episodes, num_time_steps + 1, obs_dim))
    obs_cache = obs_cache.at[:, 0].set(init_obs)

    step_keys = random.split(rng_key, num_time_steps)
    time_indices = jnp.arange(num_time_steps, dtype=jnp.int32)

    (_, _, _, final_obs_cache, _), (all_designs, all_rewards) = jax.lax.scan(
        f=step_fn,
        init=(init_obs, init_design, beliefs, obs_cache, design_cache),
        xs=(step_keys, time_indices),
    )

    designs = prepend_tree(init_design, all_designs)
    return {
        "observations": final_obs_cache,
        "designs": jnp.swapaxes(designs, 0, 1),
        "rewards": jnp.swapaxes(all_rewards, 0, 1),
    }


@partial(
    nnx.jit,
    static_argnames=("discount", "num_design_samples", "risk_param"),
)
def evaluate_target(
    rng_key: PRNGKey,
    batch: BeliefBatch,
    policy: BeliefGaussPolicy,
    targets: BeliefCriticEnsemble,
    *,
    discount: float,
    risk_param: float,
    entropy_mult: Array,
    num_design_samples: int,
) -> Array:
    """Risk-sensitive TD values in ``T_eta``-space, per transition.

    Args:
        rng_key: PRNGKey
            Random key for sampling next designs.
        batch: BeliefBatch
            Sampled flat-transition batch.
        policy: BeliefGaussPolicy
            Current online policy. Used to sample next-state designs.
        targets: BeliefCriticEnsemble
            Target critic ensemble providing the bootstrap Q-values.
        discount: float
            Reward discount.
        risk_param: float
            Risk parameter.
        entropy_mult: Array
            SAC entropy coefficient (scalar).
        num_design_samples: int
            Number of design samples per state for the risk-sensitive
            soft value estimate (M).

    Returns:
        Array
            TD values in ``T_eta``-space, shape ``(B,)``.
    """
    h_target_next = targets._hidden(batch.next_belief, batch.next_observation)
    h_policy_next = policy._hidden(batch.next_belief, batch.next_observation)

    dist_next, _ = policy._dist(h_policy_next)
    design_next, log_prob_next = dist_next.sample_and_log_prob(
        seed=rng_key, sample_shape=(num_design_samples,)
    )

    q_all_next = targets.evaluate_ensemble_batched(h_target_next, design_next)
    q_min_next = jnp.min(q_all_next, axis=0)

    Y_next = q_min_next - entropy_mult * log_prob_next
    V_next = soft_value(Y_next, risk_param)

    td = batch.reward + discount * (1.0 - batch.terminal) * V_next
    return exp_transform(td, risk_param)


def critic_loss(
    values: Array,
    batch: BeliefBatch,
    critics: BeliefCriticEnsemble,
    risk_param: float,
) -> Array:
    """MSE in ``T_eta``-space between per-head Q and shared values.

    Args:
        values: Array
            Pre-computed TD values in ``T_eta``-space, shape ``(B,)``.
        batch: BeliefBatch
            Sampled flat-transition batch.
        critics: BeliefCriticEnsemble
            Online critic ensemble.
        risk_param: float
            Risk parameter.

    Returns:
        Array
            Scalar critic loss.
    """
    h_curr = critics._hidden(batch.belief, batch.observation)
    q_pred = critics.evaluate_ensemble(h_curr, batch.design)
    pred_T = exp_transform(q_pred, risk_param)
    return jnp.mean((pred_T - values[None, :]) ** 2)


def policy_loss(
    rng_key: PRNGKey,
    batch: BeliefBatch,
    policy: BeliefGaussPolicy,
    critics: BeliefCriticEnsemble,
    *,
    risk_param: float,
    entropy_mult: Array,
    num_design_samples: int,
) -> tuple[Array, Array]:
    """Risk-sensitive SAC policy loss, evaluated at fresh policy samples.

    Args:
        rng_key: PRNGKey
            Random key for design sampling.
        batch: BeliefBatch
            Sampled flat-transition batch.
        policy: BeliefGaussPolicy
            Online policy whose parameters receive the gradient.
        critics: BeliefCriticEnsemble
            Online critic ensemble (post-update; treated as constant
            w.r.t. its own params via ``argnums=0`` in the calling
            ``value_and_grad``).
        risk_param: float
            Risk parameter.
        entropy_mult: Array
            SAC entropy coefficient (scalar).
        num_design_samples: int
            Number of design samples per state (M).

    Returns:
        tuple[Array, Array]
            ``(loss, log_prob_mean)`` — scalar policy loss and the mean
            log-probability of the sampled designs, used by the entropy
            update.
    """
    h_policy = policy._hidden(batch.belief, batch.observation)
    dist, _ = policy._dist(h_policy)
    design_curr, log_prob_curr = dist.sample_and_log_prob(
        seed=rng_key, sample_shape=(num_design_samples,)
    )

    h_crit = critics._hidden(batch.belief, batch.observation)
    q_all = critics.evaluate_ensemble_batched(h_crit, design_curr)
    q_min = jnp.min(q_all, axis=0)

    Y = q_min - entropy_mult * log_prob_curr
    loss = -jnp.mean(exp_transform(Y, risk_param))
    return loss, jnp.mean(log_prob_curr)


@partial(nnx.jit, static_argnames=("risk_param",))
def update_critic(
    values: Array,
    batch: BeliefBatch,
    critics: BeliefCriticEnsemble,
    critic_opt: nnx.Optimizer,
    *,
    risk_param: float,
) -> Array:
    """One critic gradient step.

    Takes pre-computed ``values`` (produced by a separately-jit'd
    ``evaluate_target`` call) and runs a single Adam step on ``critics``.
    """

    def _loss(c):
        return critic_loss(values=values, batch=batch, critics=c, risk_param=risk_param)

    loss, grads = nnx.value_and_grad(_loss)(critics)
    critic_opt.update(critics, grads)
    return loss


@partial(
    nnx.jit,
    static_argnames=("risk_param", "num_design_samples"),
)
def update_policy(
    rng_key: PRNGKey,
    batch: BeliefBatch,
    policy: BeliefGaussPolicy,
    policy_opt: nnx.Optimizer,
    critics: BeliefCriticEnsemble,
    *,
    risk_param: float,
    entropy_mult: Array,
    num_design_samples: int,
) -> tuple[Array, Array]:
    """One policy gradient step using the post-update critic.

    Returns the policy loss alongside ``log_prob_mean``: the mean
    log-probability of the sampled designs, supplied as an aux output
    of ``policy_loss`` so the SAC v2 entropy update can consume it
    without a second forward pass.
    """

    def _loss(p, c):
        return policy_loss(
            rng_key=rng_key,
            batch=batch,
            policy=p,
            critics=c,
            risk_param=risk_param,
            entropy_mult=entropy_mult,
            num_design_samples=num_design_samples,
        )

    (loss, log_prob_mean), grads = nnx.value_and_grad(
        f=_loss, argnums=0, has_aux=True
    )(policy, critics)
    policy_opt.update(policy, grads)
    return loss, log_prob_mean


def entropy_loss(
    entropy_mult: EntropyMult,
    entropy_target: Array,
    log_prob: Array,
) -> Array:
    """SAC v2 dual loss for the entropy multiplier (rlkit form)."""
    return -entropy_mult.log_value.value * jax.lax.stop_gradient(
        log_prob + entropy_target
    )


@nnx.jit
def update_entropy(
    entropy_mult: EntropyMult,
    entropy_opt: nnx.Optimizer,
    entropy_target: Array,
    log_prob: Array,
) -> Array:
    """One Adam step on ``log entropy_mult`` against the SAC v2 dual loss."""

    def _loss(m):
        return entropy_loss(
            entropy_mult=m, entropy_target=entropy_target, log_prob=log_prob
        )

    loss, grads = nnx.value_and_grad(_loss)(entropy_mult)
    entropy_opt.update(entropy_mult, grads)
    return loss


@partial(nnx.jit, static_argnames=("polyak_lr",))
def update_target(
    targets: BeliefCriticEnsemble,
    critics: BeliefCriticEnsemble,
    polyak_lr: float,
) -> None:
    """In-place Polyak averaging of the target critic.

    Args:
        targets: BeliefCriticEnsemble
            Target ensemble, mutated in place.
        critics: BeliefCriticEnsemble
            Online ensemble providing the new parameter values.
        polyak_lr: float
            Soft-update step.
    """
    t_params = nnx.state(targets, nnx.Param)
    o_params = nnx.state(critics, nnx.Param)
    new_params = jax.tree.map(
        lambda o, t: polyak_lr * o + (1.0 - polyak_lr) * t,
        o_params,
        t_params,
    )
    nnx.update(targets, new_params)


def actor_critic(
    rng_key: PRNGKey,
    num_time_steps: int,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    policy: BeliefGaussPolicy,
    critics: BeliefCriticEnsemble,
    targets: BeliefCriticEnsemble,
    *,
    alpha: float,
    num_epochs: int,
    num_sim_envs: int,
    num_grad_steps_per_env_step: int = 1,
    num_design_samples: int,
    max_buffer_size: int,
    min_buffer_size: int,
    batch_size: int,
    discount: float = 0.99,
    policy_lr: float = 3e-4,
    critic_lr: float = 3e-4,
    polyak_lr: float = 0.005,
    entropy_lr: float | None = 3e-4,
    entropy_mult: float = 1.0,
    entropy_decay: float = 0.0,
    callback: Callable | None = None,
) -> BeliefGaussPolicy:
    """Risk-sensitive SAC training loop on the BA-MDP, belief-conditioned variant.

    Standard off-policy SAC cadence: every env step is followed by
    ``num_grad_steps_per_env_step`` gradient updates on a freshly
    sampled batch. The transition replay buffer stores
    ``(belief, obs, design, reward, next_belief, next_obs, terminal)``
    rows; networks see one decision time at a time.

    - Warm-up: collect rollouts under the current ``policy`` (no
      gradient steps) until the buffer holds at least
      ``min_buffer_size`` transitions.
    - Per epoch: roll one parallel episode of ``num_sim_envs`` × ``T``
      env-steps, pushing ``num_sim_envs`` transitions per step and
      taking ``num_grad_steps_per_env_step`` gradient updates after
      each push.

    Policy and critics must be pre-constructed by the caller; ``targets``
    should be an independent copy of ``critics``.

    Args:
        rng_key: PRNGKey
            Random key.
        num_time_steps: int
            Episode horizon ``T``.
        dynamics: BeliefDynamics
            Belief-conditioned transition.
        reward_fn: BAMDPReward
            Per-step reward.
        policy: BeliefGaussPolicy
            Belief- and observation-conditioned Gaussian policy, mutated
            in place.
        critics: BeliefCriticEnsemble
            Online critic ensemble, mutated in place.
        targets: BeliefCriticEnsemble
            Target critic ensemble, Polyak-averaged from ``critics``.
        alpha: float
            Sibson robustness parameter in ``(0, 1]``. Internally
            converted to ``risk_param = (alpha - 1) / alpha``.
        num_epochs: int
            Number of training epochs (one parallel episode each).
        num_sim_envs: int
            Parallel envs ``N`` rolled out per epoch.
        num_grad_steps_per_env_step: int
            Gradient updates taken after each env-step push (default 1
            — standard SAC cadence).
        num_design_samples: int
            Designs drawn per state in the V-estimate and policy loss
            (M).
        max_buffer_size: int
            Replay-buffer capacity in transitions.
        min_buffer_size: int
            Buffer size at which the warm-up phase ends and per-epoch
            gradient updates begin.
        batch_size: int
            Transitions per gradient step.
        discount: float
            Reward discount factor gamma.
        policy_lr: float
            Adam learning rate for the policy.
        critic_lr: float
            Adam learning rate for the critic ensemble.
        polyak_lr: float
            Target-network soft-update step.
        entropy_lr: float | None
            Adam learning rate for the SAC v2 dual update on
            ``log entropy_mult``. ``None`` keeps the multiplier fixed at
            ``entropy_mult``.
        entropy_mult: float
            Initial value of the SAC entropy multiplier.
        entropy_decay: float
            Per-epoch decrement applied to ``entropy_target``. Only
            takes effect when ``entropy_lr`` is set.
        callback: Callable | None
            ``fn(epoch)`` called at the start of every training epoch
            and once more after the final epoch.

    Returns:
        BeliefGaussPolicy
            The trained online policy.
    """
    risk_param = (alpha - 1.0) / alpha

    policy_opt = nnx.Optimizer(policy, optax.adam(policy_lr), wrt=nnx.Param)
    critic_opt = nnx.Optimizer(critics, optax.adam(critic_lr), wrt=nnx.Param)

    obs_dim = dynamics.obs_dim
    design_dim = dynamics.design_dim

    entropy_mult = EntropyMult(init_value=entropy_mult)
    entropy_target = jnp.asarray(-design_dim, jnp.float32)
    entropy_opt = (
        nnx.Optimizer(entropy_mult, optax.adam(entropy_lr), wrt=nnx.Param)
        if entropy_lr is not None
        else None
    )

    rng_key, template_key = random.split(rng_key)
    belief_template = dynamics.init_belief(template_key)

    buffer = BeliefBuffer(
        capacity=max_buffer_size,
        obs_dim=obs_dim,
        design_dim=design_dim,
        belief_template=belief_template,
    )

    rng_key, np_sub = random.split(rng_key)
    np_rng = np.random.default_rng(
        int(random.randint(np_sub, (), 0, 2**31 - 1))
    )

    def _init_episode(rng_key):
        rng_key, init_key, obs_key = random.split(rng_key, 3)
        belief_keys = random.split(init_key, num_sim_envs)
        belief = jax.vmap(dynamics.init_belief)(belief_keys)
        obs_keys = random.split(obs_key, num_sim_envs)
        obs = jax.vmap(dynamics.likelihood.init)(obs_keys)
        obs_cache = jnp.zeros((num_sim_envs, num_time_steps + 1, obs_dim)).at[:, 0].set(obs)
        design_cache = jnp.zeros((num_sim_envs, num_time_steps, design_dim))
        return belief, obs, obs_cache, design_cache, rng_key

    def _collect_episode_no_grad(rng_key):
        belief, obs, obs_cache, design_cache, rng_key = _init_episode(rng_key)
        for t in range(num_time_steps):
            rng_key, step_key = random.split(rng_key)
            t_scalar = jnp.asarray(t, jnp.int32)
            (
                next_belief,
                next_obs,
                design,
                reward,
                terminal,
                obs_cache,
                design_cache,
            ) = _env_step(
                rng_key=step_key,
                policy=policy,
                dynamics=dynamics,
                reward_fn=reward_fn,
                alpha=alpha,
                belief=belief,
                obs=obs,
                obs_cache=obs_cache,
                design_cache=design_cache,
                t=t_scalar,
                num_sim_envs=num_sim_envs,
                num_time_steps=num_time_steps,
            )
            buffer.push(
                BeliefBatch(
                    belief=belief,
                    observation=obs,
                    design=design,
                    reward=reward,
                    next_belief=next_belief,
                    next_observation=next_obs,
                    terminal=terminal,
                )
            )
            belief, obs = next_belief, next_obs
        return rng_key

    while not buffer.ready(min_buffer_size):
        rng_key = _collect_episode_no_grad(rng_key)

    for epoch in range(num_epochs):
        if callback is not None:
            callback(epoch)

        belief, obs, obs_cache, design_cache, rng_key = _init_episode(rng_key)
        for t in range(num_time_steps):
            rng_key, step_key = random.split(rng_key)
            t_scalar = jnp.asarray(t, jnp.int32)
            (
                next_belief,
                next_obs,
                design,
                reward,
                terminal,
                obs_cache,
                design_cache,
            ) = _env_step(
                rng_key=step_key,
                policy=policy,
                dynamics=dynamics,
                reward_fn=reward_fn,
                alpha=alpha,
                belief=belief,
                obs=obs,
                obs_cache=obs_cache,
                design_cache=design_cache,
                t=t_scalar,
                num_sim_envs=num_sim_envs,
                num_time_steps=num_time_steps,
            )
            buffer.push(
                BeliefBatch(
                    belief=belief,
                    observation=obs,
                    design=design,
                    reward=reward,
                    next_belief=next_belief,
                    next_observation=next_obs,
                    terminal=terminal,
                )
            )
            for _ in range(num_grad_steps_per_env_step):
                rng_key, target_key, policy_key = random.split(rng_key, 3)
                batch = buffer.sample(batch_size, np_rng)
                values = evaluate_target(
                    rng_key=target_key,
                    batch=batch,
                    policy=policy,
                    targets=targets,
                    discount=discount,
                    risk_param=risk_param,
                    entropy_mult=entropy_mult.value,
                    num_design_samples=num_design_samples,
                )
                update_critic(
                    values=values,
                    batch=batch,
                    critics=critics,
                    critic_opt=critic_opt,
                    risk_param=risk_param,
                )
                _, log_prob = update_policy(
                    rng_key=policy_key,
                    batch=batch,
                    policy=policy,
                    policy_opt=policy_opt,
                    critics=critics,
                    risk_param=risk_param,
                    entropy_mult=entropy_mult.value,
                    num_design_samples=num_design_samples,
                )
                if entropy_opt is not None:
                    update_entropy(
                        entropy_mult=entropy_mult,
                        entropy_opt=entropy_opt,
                        entropy_target=entropy_target,
                        log_prob=log_prob,
                    )
                update_target(targets, critics, polyak_lr)
            belief, obs = next_belief, next_obs

        if entropy_opt is not None:
            entropy_target -= entropy_decay

    if callback is not None:
        callback(num_epochs)

    return policy
