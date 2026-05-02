"""
Risk-sensitive soft policy-critic on the BA-MDP, belief-conditioned variant
with per-step off-policy SAC cadence.

Each env step is followed by ``num_updates_per_epoch`` gradient
updates on a freshly sampled batch from a transition-flat replay buffer.
The "state" of the underlying MDP is ``(belief, observation)``: networks
see one decision time at a time, with no history dimension.
"""

from __future__ import annotations

from functools import partial
from typing import Callable

from flax import nnx
import jax
from jax import Array
from jax import random
import jax.numpy as jnp
from jax.scipy.special import logsumexp
import numpy as np
import optax

from rsed.buffer import BeliefBatch
from rsed.buffer import BeliefBuffer
from rsed.critic import BeliefCriticEnsemble
from rsed.policy import BeliefGaussPolicy
from rsed.policy.arch import EntropyMult
from rsed.types import BAMDPReward
from rsed.types import Belief
from rsed.types import BeliefDynamics
from rsed.types import PRNGKey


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


def _step_base(
    rng_key: PRNGKey,
    alpha: float,
    policy: BeliefGaussPolicy,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    belief: Belief,
    observation: Array,
    obs_cache: Array,
    design_cache: Array,
    time_idx: Array,
    num_sim_envs: int,
    num_time_steps: int,
    stochastic: bool,
) -> tuple[BeliefBatch, Array, Array]:
    """Sample a design, advance dynamics, update belief.

    Returns the populated ``BeliefBatch`` for the freshly-taken
    transition plus the updated ``(obs_cache, design_cache)``. Shared
    between ``init_episode`` and ``step_episode``.
    """
    policy_key, dyn_key, belief_key = random.split(rng_key, 3)
    next_time_idx = time_idx + 1

    _, design_sample, design_mean = policy.sample(rng_key=policy_key, belief=belief, observation=observation)
    design = jnp.where(stochastic, design_sample, design_mean)

    dyn_keys = random.split(dyn_key, num_sim_envs)
    next_observation = dynamics.sample(
        rng_key=dyn_keys,
        alpha=alpha,
        belief=belief,
        observation=observation,
        design=design,
    )
    reward = reward_fn(
        alpha=alpha,
        next_observation=next_observation,
        belief=belief,
        observation=observation,
        design=design,
    )

    next_obs_cache = obs_cache.at[:, next_time_idx].set(next_observation)
    next_design_cache = design_cache.at[:, time_idx].set(design)

    belief_keys = random.split(belief_key, num_sim_envs)
    next_belief, _ = dynamics.update_belief(
        rng_key=belief_keys,
        alpha=alpha,
        belief=belief,
        observations=next_obs_cache,
        designs=next_design_cache,
        time_index=next_time_idx,
    )

    terminal = jnp.broadcast_to(
        (next_time_idx == num_time_steps).astype(jnp.float32),
        (num_sim_envs,),
    )
    batch = BeliefBatch(
        belief=belief,
        observation=observation,
        design=design,
        reward=reward,
        next_belief=next_belief,
        next_observation=next_observation,
        terminal=terminal,
    )
    return batch, next_obs_cache, next_design_cache


def init_episode(
    rng_key: PRNGKey,
    alpha: float,
    policy: BeliefGaussPolicy,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    num_sim_envs: int,
    num_time_steps: int,
    stochastic: bool = True,
) -> tuple[BeliefBatch, Array, Array, Array]:
    """Initialise a fresh episode and take the first step.

    Returns ``(batch, obs_cache, design_cache, time_idx)`` for the
    first transition (``time_idx=0``). ``batch.terminal`` is ``1.0``
    only in the degenerate ``num_time_steps == 1`` case.
    """
    rng_key, belief_init_key, obs_init_key, step_key = random.split(rng_key, 4)

    belief_keys = random.split(belief_init_key, num_sim_envs)
    belief = jax.vmap(dynamics.init_belief)(belief_keys)
    obs_keys = random.split(obs_init_key, num_sim_envs)
    observation = jax.vmap(dynamics.likelihood.init)(obs_keys)

    obs_dim = observation.shape[-1]
    design_dim = dynamics.design_dim
    obs_cache = jnp.zeros((num_sim_envs, num_time_steps + 1, obs_dim)).at[:, 0].set(observation)
    design_cache = jnp.zeros((num_sim_envs, num_time_steps, design_dim))

    time_idx = jnp.asarray(0, jnp.int32)
    batch, next_obs_cache, next_design_cache = _step_base(
        rng_key=step_key,
        alpha=alpha,
        policy=policy,
        dynamics=dynamics,
        reward_fn=reward_fn,
        belief=belief,
        observation=observation,
        obs_cache=obs_cache,
        design_cache=design_cache,
        time_idx=time_idx,
        num_sim_envs=num_sim_envs,
        num_time_steps=num_time_steps,
        stochastic=stochastic,
    )
    return batch, next_obs_cache, next_design_cache, time_idx


def step_episode(
    rng_key: PRNGKey,
    alpha: float,
    policy: BeliefGaussPolicy,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    batch: BeliefBatch,
    obs_cache: Array,
    design_cache: Array,
    time_idx: Array,
    num_sim_envs: int,
    num_time_steps: int,
    stochastic: bool = True,
) -> tuple[BeliefBatch, Array, Array, Array]:
    """Advance one env step, auto-resetting at episode boundaries.

    Branches on ``batch.terminal[0]``: a 0 routes to the in-episode
    step (rotate ``next -> curr`` and take a new step from the rotated
    state); a 1 routes to a fresh ``init_episode``. Single source of
    truth for the episode lifecycle — callers never need to think
    about boundaries.

    Returns ``(next_batch, next_obs_cache, next_design_cache,
    next_time_idx)``. Not ``nnx.jit``-decorated so it traces cleanly
    inside an outer jit or scan; the trainer wraps it with ``nnx.jit``
    locally inside ``actor_critic``.
    """

    def _step(carry):
        batch, obs_cache, design_cache, time_idx = carry
        next_time_idx = time_idx + 1
        next_batch, next_obs_cache, next_design_cache = _step_base(
            rng_key=rng_key,
            policy=policy,
            dynamics=dynamics,
            reward_fn=reward_fn,
            alpha=alpha,
            observation=batch.next_observation,
            belief=batch.next_belief,
            obs_cache=obs_cache,
            design_cache=design_cache,
            time_idx=next_time_idx,
            num_sim_envs=num_sim_envs,
            num_time_steps=num_time_steps,
            stochastic=stochastic,
        )
        return next_batch, next_obs_cache, next_design_cache, next_time_idx

    def _reset(_carry):
        return init_episode(
            rng_key=rng_key,
            policy=policy,
            dynamics=dynamics,
            reward_fn=reward_fn,
            alpha=alpha,
            num_sim_envs=num_sim_envs,
            num_time_steps=num_time_steps,
            stochastic=stochastic,
        )

    return jax.lax.cond(batch.terminal[0] == 0.0, _step, _reset, (batch, obs_cache, design_cache, time_idx))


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
    """Eval-only rollout — ``init_episode`` then ``lax.scan(step_episode)``.

    Same kernel as the trainer; no buffer, no gradient updates.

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
    rng_key, init_key, scan_key = random.split(rng_key, 3)
    init_batch, init_obs_cache, init_design_cache, init_time_idx = init_episode(
        rng_key=init_key,
        policy=policy,
        dynamics=dynamics,
        reward_fn=reward_fn,
        alpha=alpha,
        num_sim_envs=num_episodes,
        num_time_steps=num_time_steps,
        stochastic=stochastic,
    )

    def body(carry, key):
        batch, obs_cache, design_cache, time_idx = carry
        next_batch, next_obs_cache, next_design_cache, next_time_idx = step_episode(
            rng_key=key,
            policy=policy,
            dynamics=dynamics,
            reward_fn=reward_fn,
            alpha=alpha,
            batch=batch,
            obs_cache=obs_cache,
            design_cache=design_cache,
            time_idx=time_idx,
            num_sim_envs=num_episodes,
            num_time_steps=num_time_steps,
            stochastic=stochastic,
        )
        next_carry = (next_batch, next_obs_cache, next_design_cache, next_time_idx)
        return next_carry, next_batch

    scan_keys = random.split(scan_key, num_time_steps - 1)
    (_, final_obs_cache, _, _), scanned_batches = jax.lax.scan(
        body,
        (init_batch, init_obs_cache, init_design_cache, init_time_idx),
        scan_keys,
    )

    # Per-step designs / rewards: init transition + (T-1) scanned transitions.
    designs_per_step = jnp.concatenate([init_batch.design[None], scanned_batches.design], axis=0)
    rewards_per_step = jnp.concatenate([init_batch.reward[None], scanned_batches.reward], axis=0)
    # Prepend a leading zero design so the design array shape matches
    # the recurrent / history variants' (N, T+1, design_dim).
    init_design = jnp.zeros_like(init_batch.design)
    designs = jnp.concatenate([init_design[None], designs_per_step], axis=0)

    return {
        "observations": final_obs_cache,
        "designs": jnp.swapaxes(designs, 0, 1),
        "rewards": jnp.swapaxes(rewards_per_step, 0, 1),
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
    design_next, log_prob_next = dist_next.sample_and_log_prob(seed=rng_key, sample_shape=(num_design_samples,))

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
    design_curr, log_prob_curr = dist.sample_and_log_prob(seed=rng_key, sample_shape=(num_design_samples,))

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

    def _loss(_critics):
        return critic_loss(values=values, batch=batch, critics=_critics, risk_param=risk_param)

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

    def _loss(_policy, _critics):
        return policy_loss(
            rng_key=rng_key,
            batch=batch,
            policy=_policy,
            critics=_critics,
            risk_param=risk_param,
            entropy_mult=entropy_mult,
            num_design_samples=num_design_samples,
        )

    (loss, log_prob_mean), grads = nnx.value_and_grad(f=_loss, argnums=0, has_aux=True)(policy, critics)
    policy_opt.update(policy, grads)
    return loss, log_prob_mean


def entropy_loss(
    entropy_mult: EntropyMult,
    entropy_target: Array,
    log_prob: Array,
) -> Array:
    """SAC v2 dual loss for the entropy multiplier (rlkit form)."""
    return -entropy_mult.log_value.value * jax.lax.stop_gradient(log_prob + entropy_target)


@nnx.jit
def update_entropy(
    entropy_mult: EntropyMult,
    entropy_opt: nnx.Optimizer,
    entropy_target: Array,
    log_prob: Array,
) -> Array:
    """One Adam step on ``log entropy_mult`` against the SAC v2 dual loss."""

    def _loss(m):
        return entropy_loss(entropy_mult=m, entropy_target=entropy_target, log_prob=log_prob)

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
    num_updates_per_epoch: int = 1,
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
    ``num_updates_per_epoch`` gradient updates on a freshly
    sampled batch. The transition replay buffer stores
    ``(belief, obs, design, reward, next_belief, next_obs, terminal)``
    rows; networks see one decision time at a time.

    - Warm-up: collect rollouts under the current ``policy`` (no
      gradient steps) until the buffer holds at least
      ``min_buffer_size`` transitions.
    - Per epoch: roll one parallel episode of ``num_sim_envs`` × ``T``
      env-steps, pushing ``num_sim_envs`` transitions per step and
      taking ``num_updates_per_epoch`` gradient updates after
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
        num_updates_per_epoch: int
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

    step_episode_jit = nnx.jit(
        step_episode,
        static_argnames=("reward_fn", "alpha", "num_sim_envs", "num_time_steps", "stochastic"),
    )

    policy_opt = nnx.Optimizer(policy, optax.adam(policy_lr), wrt=nnx.Param)
    critic_opt = nnx.Optimizer(critics, optax.adam(critic_lr), wrt=nnx.Param)

    obs_dim = dynamics.obs_dim
    design_dim = dynamics.design_dim

    entropy_mult = EntropyMult(init_value=entropy_mult)
    entropy_target = jnp.asarray(-design_dim, jnp.float32)
    entropy_opt = nnx.Optimizer(entropy_mult, optax.adam(entropy_lr), wrt=nnx.Param) if entropy_lr != 0.0 else None

    rng_key, template_key = random.split(rng_key)
    belief_template = dynamics.init_belief(template_key)

    buffer = BeliefBuffer(
        capacity=max_buffer_size,
        obs_dim=obs_dim,
        design_dim=design_dim,
        belief_template=belief_template,
    )

    rng_key, np_sub = random.split(rng_key)
    np_rng = np.random.default_rng(int(random.randint(np_sub, (), 0, 2**31 - 1)))

    # Initial state: a freshly-init'd episode with one transition emitted.
    rng_key, init_key = random.split(rng_key)
    batch, obs_cache, design_cache, time_idx = init_episode(
        rng_key=init_key,
        alpha=alpha,
        policy=policy,
        dynamics=dynamics,
        reward_fn=reward_fn,
        num_sim_envs=num_sim_envs,
        num_time_steps=num_time_steps,
        stochastic=True,
    )
    buffer.push(batch)

    while not buffer.ready(min_buffer_size):
        rng_key, step_key = random.split(rng_key)
        batch, obs_cache, design_cache, time_idx = step_episode_jit(
            rng_key=step_key,
            alpha=alpha,
            policy=policy,
            dynamics=dynamics,
            reward_fn=reward_fn,
            batch=batch,
            obs_cache=obs_cache,
            design_cache=design_cache,
            time_idx=time_idx,
            num_sim_envs=num_sim_envs,
            num_time_steps=num_time_steps,
            stochastic=True,
        )
        buffer.push(batch)

    total_steps = num_epochs * num_time_steps
    for global_step in range(total_steps):
        if global_step % num_time_steps == 0 and callback is not None:
            callback(global_step // num_time_steps)

        rng_key, step_key = random.split(rng_key)
        batch, obs_cache, design_cache, time_idx = step_episode_jit(
            rng_key=step_key,
            policy=policy,
            dynamics=dynamics,
            reward_fn=reward_fn,
            alpha=alpha,
            batch=batch,
            obs_cache=obs_cache,
            design_cache=design_cache,
            time_idx=time_idx,
            num_sim_envs=num_sim_envs,
            num_time_steps=num_time_steps,
            stochastic=True,
        )
        buffer.push(batch)

        for _ in range(num_updates_per_epoch):
            rng_key, target_key, policy_key = random.split(rng_key, 3)
            sampled = buffer.sample(batch_size, np_rng)
            values = evaluate_target(
                rng_key=target_key,
                batch=sampled,
                policy=policy,
                targets=targets,
                discount=discount,
                risk_param=risk_param,
                entropy_mult=entropy_mult.value,
                num_design_samples=num_design_samples,
            )
            update_critic(
                values=values,
                batch=sampled,
                critics=critics,
                critic_opt=critic_opt,
                risk_param=risk_param,
            )
            _, log_prob = update_policy(
                rng_key=policy_key,
                batch=sampled,
                policy=policy,
                policy_opt=policy_opt,
                critics=critics,
                risk_param=risk_param,
                entropy_mult=entropy_mult.value,
                num_design_samples=num_design_samples,
            )
            update_target(targets, critics, polyak_lr)

    if callback is not None:
        callback(num_epochs)

    return policy
