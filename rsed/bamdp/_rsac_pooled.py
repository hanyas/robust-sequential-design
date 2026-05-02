"""
Risk-sensitive soft policy-critic on the BA-MDP, set-encoder variant.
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

from rsed.buffer import PooledBatch
from rsed.buffer import PooledBuffer
from rsed.critic import PooledHistoryCriticEnsemble
from rsed.inference import Cache
from rsed.policy import EntropyMult
from rsed.policy import PooledHistoryGaussPolicy
from rsed.types import BAMDPReward
from rsed.types import Belief
from rsed.types import BeliefDynamics
from rsed.types import PRNGKey


def exp_transform(v: Array, risk_param: float) -> Array:
    """Apply the exponential utility transform T_eta.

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


def step_policy(
    rng_key: PRNGKey,
    cache: Cache,
    belief: Belief,
    *,
    alpha: float,
    policy: PooledHistoryGaussPolicy,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    num_sim_envs: int,
    num_time_steps: int,
    stochastic: bool,
    time_index: int,
) -> tuple[Cache, Belief, PooledBatch]:
    """A single BA-MDP rollout step (analogue of ``smc_step``).

    1-indexed ``time_index`` runs from ``1`` to ``num_time_steps``: the
    current observation lives at cache slot ``time_index - 1``, the
    pre-step design history is valid at slots ``0..time_index - 2``
    (mask), the new design lands at cache slot ``time_index - 1``, and
    the new observation lands at cache slot ``time_index``.

    Args:
        rng_key: PRNGKey
            Random key.
        cache: Cache
            Trajectory caches at the start of the step.
        belief: Belief
            Per-env belief at the start of the step.
        alpha: float
            Sibson robustness parameter threaded into ``dynamics`` and
            ``reward_fn``.
        policy: PooledHistoryGaussPolicy
            Set-encoder Gaussian policy.
        dynamics: BeliefDynamics
            Belief-conditioned transition.
        reward_fn: BAMDPReward
            Per-step reward.
        num_sim_envs: int
            Parallel envs ``N``.
        num_time_steps: int
            Episode horizon ``T``.
        stochastic: bool
            If ``True``, sample from the policy; otherwise use the mean.
        time_index: int
            1-indexed decision time of this step.

    Returns:
        tuple[Cache, Belief, PooledBatch]
            Updated cache, updated belief, and the per-step transition
            row consumed by ``PooledBuffer``.
    """
    policy_key, dynamics_key, belief_key = random.split(rng_key, 3)

    mask = jnp.arange(num_time_steps) < (time_index - 1)
    next_mask = jnp.arange(num_time_steps) < time_index

    mask_size = (num_sim_envs, num_time_steps)
    mask = jnp.broadcast_to(mask, mask_size).astype(jnp.float32)
    next_mask = jnp.broadcast_to(next_mask, mask_size).astype(jnp.float32)

    _, design_sample, design_mean = policy.sample(
        rng_key=policy_key,
        observations=cache.observations,
        designs=cache.designs,
        mask=mask,
    )
    design = jnp.where(stochastic, design_sample, design_mean)

    curr_obs = cache.observations[:, time_index - 1]
    next_obs = dynamics.sample(
        rng_key=random.split(dynamics_key, num_sim_envs),
        alpha=alpha,
        belief=belief,
        observation=curr_obs,
        design=design,
    )
    reward = reward_fn(
        alpha=alpha,
        next_observation=next_obs,
        belief=belief,
        observation=curr_obs,
        design=design,
    )

    next_cache = Cache(
        observations=cache.observations.at[:, time_index].set(next_obs),
        designs=cache.designs.at[:, time_index - 1].set(design),
    )

    next_belief, _ = dynamics.update_belief(
        rng_key=random.split(belief_key, num_sim_envs),
        alpha=alpha,
        belief=belief,
        observations=next_cache.observations,
        designs=next_cache.designs,
        time_index=time_index,
    )

    terminal = jnp.broadcast_to(
        (time_index == num_time_steps).astype(jnp.float32),
        (num_sim_envs,),
    )
    transition = PooledBatch(
        observations=next_cache.observations,
        designs=next_cache.designs,
        mask=mask,
        next_mask=next_mask,
        reward=reward,
        terminal=terminal,
    )
    return next_cache, next_belief, transition


@partial(
    nnx.jit,
    static_argnames=(
        "reward_fn",
        "num_sim_envs",
        "num_time_steps",
        "stochastic",
    ),
)
def rollout_policy(
    rng_key: PRNGKey,
    alpha: float,
    policy: PooledHistoryGaussPolicy,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    num_time_steps: int,
    num_sim_envs: int,
    stochastic: bool = True,
) -> tuple[Cache, PooledBatch]:
    """Roll ``num_sim_envs`` parallel envs out for ``num_time_steps`` decisions.

    Mirrors ``rsed.bamdp.smc.smc_for_bamdp``: build the initial trajectory
    ``Cache`` and per-env belief, then ``jax.lax.scan`` over ``step_policy``
    for 1-indexed ``time_index`` from ``1`` to ``T``.

    Returns:
        tuple[Cache, PooledBatch]
            ``final_cache``: full obs / design trajectories after the last
            step. ``transitions``: stacked per-step ``PooledBatch`` rows
            with leading shape ``(num_time_steps, num_sim_envs, ...)``.
    """

    def loop_fn(carry, args):
        cache, belief = carry
        key, time_index = args
        next_cache, next_belief, transition = step_policy(
            rng_key=key,
            cache=cache,
            belief=belief,
            alpha=alpha,
            policy=policy,
            dynamics=dynamics,
            reward_fn=reward_fn,
            num_sim_envs=num_sim_envs,
            num_time_steps=num_time_steps,
            stochastic=stochastic,
            time_index=time_index,
        )
        return (next_cache, next_belief), transition

    rng_key, belief_key, obs_key, scan_key = random.split(rng_key, 4)

    init_belief = jax.vmap(dynamics.init_belief)(random.split(belief_key, num_sim_envs))
    init_obs = jax.vmap(dynamics.likelihood.init)(random.split(obs_key, num_sim_envs))

    design_cache = jnp.zeros((num_sim_envs, num_time_steps, dynamics.design_dim))
    obs_cache = jnp.zeros((num_sim_envs, num_time_steps + 1, dynamics.obs_dim))
    obs_cache = obs_cache.at[:, 0].set(init_obs)
    init_cache = Cache(observations=obs_cache, designs=design_cache)

    (cache, _), transitions = jax.lax.scan(
        f=loop_fn,
        init=(init_cache, init_belief),
        xs=(
            random.split(scan_key, num_time_steps),
            jnp.arange(1, num_time_steps + 1, dtype=jnp.int32),
        ),
    )

    return cache, transitions


def execute_policy(
    rng_key: PRNGKey,
    alpha: float,
    policy: PooledHistoryGaussPolicy,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    num_time_steps: int,
    num_episodes: int,
    *,
    stochastic: bool = True,
) -> dict:
    """Eval-only rollout, dict layout for symmetry with the other variants.

    Thin adapter over ``rollout_policy`` that drops the per-step
    ``PooledBatch`` masks/terminal/reward bookkeeping and returns just
    ``observations`` / ``designs`` / ``rewards``.

    Note: ``designs`` here has shape ``(N, T, design_dim)`` (the per-step
    designs, no leading zero) — different from the recurrent / belief
    variants which return ``(N, T+1, design_dim)`` (an extra zero design
    prepended at index 0).

    Args:
        rng_key: PRNGKey
            Random key.
        policy: PooledHistoryGaussPolicy
            Set-encoder Gaussian policy.
        dynamics: BeliefDynamics
            Belief-conditioned transition.
        reward_fn: BAMDPReward
            Per-step reward.
        alpha: float
            Sibson robustness parameter.
        num_time_steps: int
            Episode horizon ``T``.
        num_episodes: int
            Number of parallel episodes (``N``).
        stochastic: bool
            If ``True``, sample from the policy; otherwise use the mean.

    Returns:
        dict
            ``observations`` of shape ``(N, T+1, obs_dim)``,
            ``designs`` of shape ``(N, T, design_dim)``,
            ``rewards`` of shape ``(N, T)``.
    """
    cache, transitions = rollout_policy(
        rng_key=rng_key,
        alpha=alpha,
        policy=policy,
        dynamics=dynamics,
        reward_fn=reward_fn,
        num_sim_envs=num_episodes,
        num_time_steps=num_time_steps,
        stochastic=stochastic,
    )
    return {
        "observations": cache.observations,
        "designs": cache.designs,
        "rewards": jnp.swapaxes(transitions.reward, 0, 1),
    }


@partial(
    nnx.jit,
    static_argnames=("risk_param", "discount", "num_design_samples"),
)
def evaluate_targets(
    rng_key: PRNGKey,
    batch: PooledBatch,
    policy: PooledHistoryGaussPolicy,
    targets: PooledHistoryCriticEnsemble,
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
        policy: PooledHistoryGaussPolicy
            Current online policy. Used to sample next-state designs.
        target: PooledHistoryCriticEnsemble
            Target critic ensemble, evaluated at the next state.
        batch: PooledBatch
            Sampled transitions.
        risk_param: float
            Risk parameter.
        entropy_mult: float
            SAC entropy coefficient.
        discount: float
            Reward discount.
        num_design_samples: int
            Number of design samples per state for the risk-sensitive
            soft value estimate (M).

    Returns:
        Array
            TD values in ``T_eta``-space, shape ``(B,)``.
    """
    h_policy_next = policy.encode(
        observations=batch.observations,
        designs=batch.designs,
        mask=batch.next_mask,
    )
    dist_next, _ = policy._dist(h_policy_next)
    design_next, log_prob_next = dist_next.sample_and_log_prob(seed=rng_key, sample_shape=(num_design_samples,))

    h_target_next = targets.encode(
        observations=batch.observations,
        designs=batch.designs,
        mask=batch.next_mask,
    )
    q_all_next = targets.evaluate_ensemble_batched(hidden=h_target_next, designs=design_next)
    q_min_next = jnp.min(q_all_next, axis=0)

    Y_next = q_min_next - entropy_mult * log_prob_next
    V_next = soft_value(Y_next, risk_param)

    td = batch.reward + discount * (1.0 - batch.terminal) * V_next
    return exp_transform(td, risk_param)


def critic_loss(
    values: Array,
    batch: PooledBatch,
    critics: PooledHistoryCriticEnsemble,
    risk_param: float,
) -> Array:
    """MSE in ``T_eta``-space between per-head Q and shared values.

    Args:
        critics: PooledHistoryCriticEnsemble
            Online critic ensemble.
        batch: PooledBatch
            Sampled transitions.
        values: Array
            Pre-computed TD values in ``T_eta``-space, shape ``(B,)``.
        risk_param: float
            Risk parameter.

    Returns:
        Array
            Scalar critic loss.
    """
    h_curr = critics.encode(observations=batch.observations, designs=batch.designs, mask=batch.mask)
    design = jnp.sum((batch.next_mask - batch.mask)[..., None] * batch.designs, axis=-2)
    q_pred = critics.evaluate_ensemble(hidden=h_curr, design=design)
    pred_T = exp_transform(q_pred, risk_param)
    return jnp.mean((pred_T - values[None, :]) ** 2)


def policy_loss(
    rng_key: PRNGKey,
    batch: PooledBatch,
    policy: PooledHistoryGaussPolicy,
    critics: PooledHistoryCriticEnsemble,
    *,
    risk_param: float,
    entropy_mult: Array,
    num_design_samples: int,
) -> tuple[Array, Array]:
    """Risk-sensitive SAC policy loss, evaluated at fresh policy samples.

    Args:
        rng_key: PRNGKey
            Random key for action sampling.
        policy: PooledHistoryGaussPolicy
            Online policy whose parameters receive the gradient.
        critics: PooledHistoryCriticEnsemble
            Online critic ensemble (post-update; treated as constant w.r.t.
            its own params via ``argnums=0`` in the calling
            ``value_and_grad``).
        batch: PooledBatch
            Sampled transitions.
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
    h_policy = policy.encode(observations=batch.observations, designs=batch.designs, mask=batch.mask)
    dist, _ = policy._dist(h_policy)
    design_curr, log_prob_curr = dist.sample_and_log_prob(seed=rng_key, sample_shape=(num_design_samples,))

    h_crit = critics.encode(observations=batch.observations, designs=batch.designs, mask=batch.mask)
    q_all = critics.evaluate_ensemble_batched(hidden=h_crit, designs=design_curr)
    q_min = jnp.min(q_all, axis=0)

    Y = q_min - entropy_mult * log_prob_curr
    loss = -jnp.mean(exp_transform(Y, risk_param))
    return loss, jnp.mean(log_prob_curr)


@partial(nnx.jit, static_argnames=("risk_param",))
def update_critic(
    values: Array,
    batch: PooledBatch,
    critics: PooledHistoryCriticEnsemble,
    critic_opt: nnx.Optimizer,
    *,
    risk_param: float,
) -> Array:
    """One critic gradient step.

    Takes pre-computed ``values`` (produced by a separately-jit'd
    ``evaluate_targets`` call) and runs a single Adam step on ``critics``.
    Keeping ``evaluate_targets`` outside this jit avoids nesting an
    ``nnx.vmap`` (the ensemble axis) inside another nnx-traced function
    that already performs an ``nnx.value_and_grad``. Mirrors the structure
    of ``rsed.bamdp.rsac.update_critic``.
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
    batch: PooledBatch,
    policy: PooledHistoryGaussPolicy,
    policy_opt: nnx.Optimizer,
    critics: PooledHistoryCriticEnsemble,
    *,
    risk_param: float,
    entropy_mult: Array,
    num_design_samples: int,
) -> tuple[Array, Array]:
    """One policy gradient step using the post-update critic.

    Both ``policy`` and ``critics`` are passed to ``nnx.value_and_grad``;
    ``argnums=0`` takes the gradient w.r.t. the policy only. Passing
    ``critics`` explicitly (rather than closing over it) keeps its
    Param trace level consistent with ``policy``'s, which is required
    for the inner ``nnx.vmap`` over the critic ensemble axis.

    Returns the policy loss alongside ``log_pi_mean``: the mean
    log-probability of the sampled actions, supplied as an aux output of
    ``policy_loss`` so the SAC v2 entropy update can consume it without a
    second forward pass.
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

    (loss, log_pi_mean), grads = nnx.value_and_grad(f=_loss, argnums=0, has_aux=True)(policy, critics)
    policy_opt.update(policy, grads)
    return loss, log_pi_mean


def entropy_loss(
    entropy_mult: EntropyMult,
    entropy_target: Array,
    log_prob: Array,
) -> Array:
    """SAC v2 dual loss for the entropy multiplier (rlkit form).

    Minimises ``−log entropy_mult · sg(log_prob + entropy_target)`` in
    log-space. Gradient w.r.t. ``log entropy_mult`` is constant in the
    multiplier itself, which keeps updates well-scaled when the
    multiplier drifts; both ``log_prob`` and ``entropy_target`` are
    treated as constants via ``stop_gradient``.
    """
    return -entropy_mult.log_value.value * jax.lax.stop_gradient(log_prob + entropy_target)


@nnx.jit
def update_entropy(
    entropy_mult: EntropyMult,
    entropy_opt: nnx.Optimizer,
    entropy_target: Array,
    log_prob: Array,
) -> Array:
    """One Adam step on ``log entropy_mult`` against the SAC v2 dual loss.

    ``entropy_target`` is passed as a JAX scalar so its value can change
    per epoch (annealing) without triggering a recompile.
    """

    def _loss(m):
        return entropy_loss(
            entropy_mult=m,
            entropy_target=entropy_target,
            log_prob=log_prob,
        )

    loss, grads = nnx.value_and_grad(_loss)(entropy_mult)
    entropy_opt.update(entropy_mult, grads)
    return loss


@partial(nnx.jit, static_argnames=("polyak_lr",))
def update_target(
    targets: PooledHistoryCriticEnsemble,
    critics: PooledHistoryCriticEnsemble,
    polyak_lr: float,
) -> None:
    """In-place Polyak averaging of the target critic.

    Args:
        targets: PooledHistoryCriticEnsemble
            Target ensemble, mutated in place.
        critics: PooledHistoryCriticEnsemble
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
    alpha: float,
    policy: PooledHistoryGaussPolicy,
    critics: PooledHistoryCriticEnsemble,
    targets: PooledHistoryCriticEnsemble,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    *,
    num_epochs: int,
    num_sim_envs: int,
    num_time_steps: int,
    num_design_samples: int,
    num_updates_per_epoch: int = 64,
    max_buffer_size: int,
    min_buffer_size: int,
    batch_size: int,
    discount: float = 0.99,
    policy_lr: float = 3e-4,
    critic_lr: float = 3e-4,
    polyak_lr: float = 0.005,
    entropy_lr: float = 3e-4,
    entropy_mult: float = 1.0,
    entropy_decay: float = 0.0,
    callback: Callable | None = None,
) -> PooledHistoryGaussPolicy:
    """Risk-sensitive SAC training loop (set encoder), batched cadence.

    - Warm-up: before the first epoch, run rollouts repeatedly until the
      buffer holds at least ``min_buffer_size`` transitions.
    - Per epoch: collect one rollout of ``num_sim_envs`` parallel envs for
      ``T`` decisions, push the ``num_sim_envs * T`` transitions into the
      buffer, then take ``num_updates_per_epoch`` SAC updates (critic step →
      policy step → polyak step) on freshly sampled batches.

    Policy and critics must be pre-constructed by the caller;
    ``target`` should be an independent copy of ``critics`` (e.g.
    ``nnx.clone(critics)``).

    Args:
        rng_key: PRNGKey
            Random key.
        num_time_steps: int
            Episode horizon ``T``.
        dynamics: BeliefDynamics
            Belief-conditioned transition.
        reward_fn: BAMDPReward
            Per-step reward.
        policy: PooledHistoryGaussPolicy
            Set-encoder Gaussian policy, mutated in place.
        critics: PooledHistoryCriticEnsemble
            Online critic ensemble, mutated in place.
        targets: PooledHistoryCriticEnsemble
            Target critic ensemble, Polyak-averaged from ``critics``.
        alpha: float
            Sibson robustness parameter in ``(0, 1]``. Internally
            converted to ``risk_param = (alpha - 1) / alpha``.
        init_entropy_mult: float
            Initial value of the SAC entropy multiplier (held in an
            ``EntropyMult`` module). With ``entropy_lr=None`` this is
            also the fixed value used throughout training.
        entropy_lr: float | None
            Adam learning rate for the SAC v2 dual update on
            ``log entropy_mult``. ``None`` (default) keeps the
            multiplier fixed at ``init_entropy_mult``.
        entropy_decay: float
            Per-epoch decay fpolicy applied to ``entropy_target``. Only takes
            effect when ``entropy_lr`` is set.
        num_epochs: int
            Number of training epochs.
        num_sim_envs: int
            Parallel envs ``N``. Each epoch's collection yields ``N * T``
            transitions.
        num_design_samples: int
            Design samples per state for the soft value and the policy loss.
        max_buffer_size: int
            Replay buffer capacity in transitions.
        batch_size: int
            Transitions per gradient step.
        min_buffer_size: int
            Buffer size at which the warm-up phase ends and per-epoch
            gradient updates begin.
        num_updates_per_epoch: int
            Gradient updates per epoch.
        discount: float
            Reward discount.
        policy_lr: float
            Adam learning rate for the policy.
        critic_lr: float
            Adam learning rate for the critic ensemble.
        polyak_lr: float
            Target-network soft-update step.
        callback: Callable | None
            ``fn(epoch)`` called at the start of every training epoch and
            once more after the final epoch.

    Returns:
        PooledHistoryGaussPolicy
            The trained policy module.
    """
    risk_param = (alpha - 1.0) / alpha

    policy_opt = nnx.Optimizer(policy, optax.adam(policy_lr), wrt=nnx.Param)
    critic_opt = nnx.Optimizer(critics, optax.adam(critic_lr), wrt=nnx.Param)

    obs_dim = dynamics.obs_dim
    design_dim = dynamics.design_dim

    entropy_mult = EntropyMult(init_value=entropy_mult)
    entropy_target = jnp.asarray(-design_dim, jnp.float32)
    entropy_opt = nnx.Optimizer(entropy_mult, optax.adam(entropy_lr), wrt=nnx.Param) if entropy_lr != 0.0 else None

    buffer = PooledBuffer(
        obs_dim=obs_dim,
        design_dim=design_dim,
        num_time_steps=num_time_steps,
        capacity=max_buffer_size,
    )

    rng_key, np_sub = random.split(rng_key)
    np_rng = np.random.default_rng(int(random.randint(np_sub, (), 0, 2**31 - 1)))

    while not buffer.ready(min_buffer_size):
        rng_key, rollout_key = random.split(rng_key)
        _, transitions = rollout_policy(
            rng_key=rollout_key,
            alpha=alpha,
            policy=policy,
            dynamics=dynamics,
            reward_fn=reward_fn,
            num_sim_envs=num_sim_envs,
            num_time_steps=num_time_steps,
        )
        flat = jax.tree.map(lambda x: x.reshape(-1, *x.shape[2:]), transitions)
        buffer.push(flat)

    for epoch in range(num_epochs):
        if callback is not None:
            callback(epoch)

        rng_key, rollout_key = random.split(rng_key)
        _, transitions = rollout_policy(
            rng_key=rollout_key,
            alpha=alpha,
            policy=policy,
            dynamics=dynamics,
            reward_fn=reward_fn,
            num_sim_envs=num_sim_envs,
            num_time_steps=num_time_steps,
        )
        flat = jax.tree.map(lambda x: x.reshape(-1, *x.shape[2:]), transitions)
        buffer.push(flat)

        for _ in range(num_updates_per_epoch):
            rng_key, target_key, policy_key = random.split(rng_key, 3)
            batch = buffer.sample(batch_size, np_rng)
            values = evaluate_targets(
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
                critics=critics,
                policy_opt=policy_opt,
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

        if entropy_opt is not None:
            entropy_target -= entropy_decay

    if callback is not None:
        callback(num_epochs)

    return policy
