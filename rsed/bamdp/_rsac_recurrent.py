"""
Risk-sensitive soft policy-critic on the BA-MDP, recurrent-history variant.

Networks condition on a GRU encoding of the ``(observation, design)``
history. The replay buffer stores whole episodes and samples R2D2-style
windows, so gradient updates see time-major sequences.
"""

from __future__ import annotations

from functools import partial
from typing import Callable

from flax import nnx
import jax
from jax import Array
from jax import random
import jax.numpy as jnp
import numpy as np
import optax

from rsed.bamdp._rsac_core import exp_transform
from rsed.bamdp._rsac_core import init_entropy_state
from rsed.bamdp._rsac_core import masked_mean
from rsed.bamdp._rsac_core import soft_value
from rsed.bamdp._rsac_core import update_entropy
from rsed.bamdp._rsac_core import update_target
from rsed.buffer import EpisodeBatch
from rsed.buffer import EpisodeBuffer
from rsed.critic import RecurrentHistoryCriticEnsemble
from rsed.inference import Cache
from rsed.policy import RecurrentHistoryGaussPolicy
from rsed.types import BAMDPReward
from rsed.types import Belief
from rsed.types import BeliefDynamics


def step_policy(
    rng_key: Array,
    cache: Cache,
    belief: Belief,
    carry: list[Array],
    *,
    alpha: float,
    policy: RecurrentHistoryGaussPolicy,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    num_sim_envs: int,
    stochastic: bool,
    time_index: int,
) -> tuple[Cache, Belief, list[Array], Array]:
    """A single BA-MDP recurrent rollout step (analogue of ``smc_step``).

    1-indexed ``time_index`` runs from ``1`` to ``num_time_steps``: the
    current observation lives at cache slot ``time_index - 1``, the
    previous design at slot ``time_index - 2`` (wraps to ``T - 1`` at
    ``time_index = 1`` — still zero, since that slot is only written at
    the final step), the new design lands at slot ``time_index - 1``,
    and the new observation at slot ``time_index``.

    Args:
        rng_key: Array
            Random key.
        cache: Cache
            Trajectory caches at the start of the step.
        belief: Belief
            Per-env belief at the start of the step.
        carry: list[Array]
            Recurrent policy hidden state at the start of the step.
        alpha: float
            Sibson robustness parameter threaded into ``dynamics`` and
            ``reward_fn``.
        policy: RecurrentHistoryGaussPolicy
            Recurrent Gaussian policy.
        dynamics: BeliefDynamics
            Belief-conditioned transition.
        reward_fn: BAMDPReward
            Per-step reward.
        num_sim_envs: int
            Parallel simulation environments ``N``.
        stochastic: bool
            If ``True``, sample from the policy; otherwise use the mean.
        time_index: int
            1-indexed decision time of this step.

    Returns:
        tuple[Cache, Belief, list[Array], Array]
            Updated cache, updated belief, updated policy carry, and the
            scalar per-env reward of shape ``(num_sim_envs,)``.
    """
    policy_key, dynamics_key, belief_key = random.split(rng_key, 3)

    curr_obs = cache.observations[:, time_index - 1]
    prev_design = cache.designs[:, time_index - 2]

    next_carry, design_sample, design_mean = policy.sample(
        rng_key=policy_key,
        carry=carry,
        observation=curr_obs,
        design=prev_design,
    )
    design = jnp.where(stochastic, design_sample, design_mean)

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

    return next_cache, next_belief, next_carry, reward


@partial(
    nnx.jit,
    static_argnames=("reward_fn", "num_time_steps", "num_sim_envs", "stochastic"),
)
def execute_policy(
    rng_key: Array,
    alpha: float,
    policy: RecurrentHistoryGaussPolicy,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    *,
    num_time_steps: int,
    num_sim_envs: int,
    stochastic: bool = True,
) -> dict:
    """Roll out ``num_sim_envs`` parallel BA-MDP episodes under ``policy``.

    Each episode carries an inner SMC / Kalman belief cloud. The per-step
    reward is the robust one-step log-potential ``rho_t = log Psi_t``
    computed by ``reward_fn`` from the current belief. Belief is held
    only inside the rollout — the returned dict carries
    ``observations`` / ``designs`` / ``rewards`` so the (history-only)
    replay buffer can consume it directly.

    Args:
        rng_key: Array
            Random key.
        alpha: float
            Sibson robustness parameter threaded into ``dynamics`` and
            ``reward_fn``.
        policy: RecurrentHistoryGaussPolicy
            Recurrent Gaussian sampler used at every step.
        dynamics: BeliefDynamics
            Belief-conditioned transition providing ``sample`` /
            ``init_belief`` / ``update_belief``.
        reward_fn: BAMDPReward
            ``reward_fn(alpha, next_obs, belief, obs, design) -> reward``.
        num_time_steps: int
            Number of time steps per episode (T).
        num_sim_envs: int
            Number of parallel simulation environments (N).
        stochastic: bool
            If ``True``, sample from the policy; otherwise use the mean.

    Returns:
        dict
            ``observations`` of shape ``(N, T+1, obs_dim)``,
            ``designs`` of shape ``(N, T, design_dim)`` where
            ``designs[:, t]`` is the design chosen at decision time
            ``t``, and ``rewards`` of shape ``(N, T)``.
    """

    def loop_fn(inputs, args):
        cache, belief, carry = inputs
        key, time_index = args
        next_cache, next_belief, next_carry, reward = step_policy(
            rng_key=key,
            cache=cache,
            belief=belief,
            carry=carry,
            alpha=alpha,
            policy=policy,
            dynamics=dynamics,
            reward_fn=reward_fn,
            num_sim_envs=num_sim_envs,
            stochastic=stochastic,
            time_index=time_index,
        )
        return (next_cache, next_belief, next_carry), reward

    rng_key, belief_key, obs_key, scan_key = random.split(rng_key, 4)

    init_belief = jax.vmap(dynamics.init_belief)(random.split(belief_key, num_sim_envs))
    init_obs = jax.vmap(dynamics.likelihood.init)(random.split(obs_key, num_sim_envs))
    init_carry = policy.reset(num_sim_envs)

    obs_cache = jnp.zeros((num_sim_envs, num_time_steps + 1, dynamics.obs_dim))
    obs_cache = obs_cache.at[:, 0].set(init_obs)
    design_cache = jnp.zeros((num_sim_envs, num_time_steps, dynamics.design_dim))
    init_cache = Cache(observations=obs_cache, designs=design_cache)

    (cache, _, _), all_rewards = jax.lax.scan(
        f=loop_fn,
        init=(init_cache, init_belief, init_carry),
        xs=(
            random.split(scan_key, num_time_steps),
            jnp.arange(1, num_time_steps + 1, dtype=jnp.int32),
        ),
    )

    return {
        "observations": cache.observations,
        "designs": cache.designs,
        "rewards": jnp.swapaxes(all_rewards, 0, 1),
    }


@partial(
    nnx.jit,
    static_argnames=("discount", "num_design_samples", "risk_param"),
)
def compute_td_targets(
    rng_key: Array,
    batch: EpisodeBatch,
    policy: RecurrentHistoryGaussPolicy,
    targets: RecurrentHistoryCriticEnsemble,
    *,
    discount: float,
    risk_param: float,
    entropy_mult: Array,
    num_design_samples: int,
) -> Array:
    """Risk-sensitive TD values in ``T_eta``-space, per transition.

    Args:
        rng_key: Array
            Random key for sampling next designs.
        batch: EpisodeBatch
            Sampled window.
        policy: RecurrentHistoryGaussPolicy
            Current online policy. Used to sample next-state designs.
        targets: RecurrentHistoryCriticEnsemble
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
            TD values in ``T_eta``-space, shape ``(T, N)``.
    """
    h_target_all = targets.pathwise_hidden(batch.observations, batch.designs)
    h_policy_all = policy.pathwise_hidden(batch.observations, batch.designs)

    h_target_next = h_target_all[1:]
    h_policy_next = h_policy_all[1:]

    dist_next, _ = policy._dist(h_policy_next)
    design_next, log_prob_next = dist_next.sample_and_log_prob(seed=rng_key, sample_shape=(num_design_samples,))

    q_all_next = targets.evaluate_ensemble_batched(h_target_next, design_next)
    q_min_next = jnp.min(q_all_next, axis=0)

    Y_next = q_min_next - entropy_mult * log_prob_next
    V_next = soft_value(Y_next, risk_param)

    td = batch.rewards + discount * batch.continuation * V_next
    return exp_transform(td, risk_param)


def critic_loss(
    values: Array,
    batch: EpisodeBatch,
    critics: RecurrentHistoryCriticEnsemble,
    risk_param: float,
) -> tuple[Array, Array]:
    """MSE in ``T_eta``-space between per-head Q and shared values.

    Args:
        values: Array
            Pre-computed TD values in ``T_eta``-space, shape ``(T, N)``.
        batch: EpisodeBatch
            Sampled window.
        critics: RecurrentHistoryCriticEnsemble
            Online critic ensemble.
        risk_param: float
            Risk parameter.

    Returns:
        tuple[Array, Array]
            ``(loss, stop_gradient(h_curr))``. The hidden states have
            shape ``(T, N, hidden_dim)`` and are reused by the policy
            update to skip a second critic GRU scan.
    """
    h_all = critics.pathwise_hidden(batch.observations, batch.designs)
    h_curr = h_all[:-1]
    designs_curr = batch.designs[1:]

    q_all = critics.evaluate_ensemble(h_curr, designs_curr)
    pred = exp_transform(q_all, risk_param)
    sq = (pred - values[None, :, :]) ** 2

    loss = masked_mean(sq, batch.loss_mask)
    return loss, jax.lax.stop_gradient(h_curr)


def policy_loss(
    rng_key: Array,
    batch: EpisodeBatch,
    hidden: Array,
    policy: RecurrentHistoryGaussPolicy,
    critics: RecurrentHistoryCriticEnsemble,
    *,
    risk_param: float,
    entropy_mult: Array,
    num_design_samples: int,
) -> tuple[Array, Array]:
    """Risk-sensitive SAC policy loss, evaluated at fresh policy samples.

    Args:
        rng_key: Array
            Random key for design sampling.
        batch: EpisodeBatch
            Sampled window.
        hidden: Array
            Stop-gradient'd critic hidden states from the preceding
            ``critic_loss`` forward, shape ``(T, N, hidden_dim)``.
        policy: RecurrentHistoryGaussPolicy
            Online policy whose parameters receive the gradient.
        critics: RecurrentHistoryCriticEnsemble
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
            ``(loss, log_prob_mean)`` — scalar policy loss and the masked
            mean log-probability of the sampled designs, used by the
            entropy update.
    """
    h_policy_all = policy.pathwise_hidden(batch.observations, batch.designs)
    h_policy = h_policy_all[:-1]

    dist, _ = policy._dist(h_policy)
    design_curr, log_prob_curr = dist.sample_and_log_prob(seed=rng_key, sample_shape=(num_design_samples,))

    q_all = critics.evaluate_ensemble_batched(hidden, design_curr)
    q_min = jnp.min(q_all, axis=0)

    Y = q_min - entropy_mult * log_prob_curr
    loss = -masked_mean(exp_transform(Y, risk_param), batch.loss_mask)
    log_prob_mean = masked_mean(log_prob_curr, batch.loss_mask)
    return loss, log_prob_mean


@partial(nnx.jit, static_argnames=("risk_param",))
def update_critic(
    values: Array,
    batch: EpisodeBatch,
    critics: RecurrentHistoryCriticEnsemble,
    critic_opt: nnx.Optimizer,
    *,
    risk_param: float,
) -> tuple[Array, Array]:
    """One critic gradient step.

    Takes pre-computed ``values`` (produced by a separately-jit'd
    ``compute_td_targets`` call) and runs a single Adam step on
    ``critics``. Returns the loss alongside the stop-gradient'd critic
    hidden states from this forward pass, reusable by the policy update.

    Args:
        values: Array
            Pre-computed TD values in ``T_eta``-space, shape ``(T, N)``.
        batch: EpisodeBatch
            Sampled window.
        critics: RecurrentHistoryCriticEnsemble
            Online critic ensemble, mutated in place.
        critic_opt: nnx.Optimizer
            Optimizer wrapping ``critics``.
        risk_param: float
            Risk parameter.

    Returns:
        tuple[Array, Array]
            ``(loss, hidden)`` — scalar critic loss and the stop-gradient'd
            critic hidden states reused by the policy update.
    """

    def _loss(_critics):
        return critic_loss(values=values, batch=batch, critics=_critics, risk_param=risk_param)

    (loss, hidden), grads = nnx.value_and_grad(_loss, has_aux=True)(critics)
    critic_opt.update(critics, grads)
    return loss, hidden


@partial(
    nnx.jit,
    static_argnames=("risk_param", "num_design_samples"),
)
def update_policy(
    rng_key: Array,
    batch: EpisodeBatch,
    hidden: Array,
    policy: RecurrentHistoryGaussPolicy,
    policy_opt: nnx.Optimizer,
    critics: RecurrentHistoryCriticEnsemble,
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

    Returns the policy loss alongside ``log_prob_mean``: the masked mean
    log-probability of the sampled designs, supplied as an aux output of
    ``policy_loss`` so the SAC v2 entropy update can consume it without a
    second forward pass.

    Args:
        rng_key: Array
            Random key for design sampling.
        batch: EpisodeBatch
            Sampled window.
        hidden: Array
            Stop-gradient'd critic hidden states from the critic
            update, shape ``(T, N, hidden_dim)``.
        policy: RecurrentHistoryGaussPolicy
            Online policy, mutated in place.
        policy_opt: nnx.Optimizer
            Optimizer wrapping ``policy``.
        critics: RecurrentHistoryCriticEnsemble
            Online critic ensemble (held constant in this update).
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

    def _loss(_policy, _critics):
        return policy_loss(
            rng_key=rng_key,
            batch=batch,
            hidden=hidden,
            policy=_policy,
            critics=_critics,
            risk_param=risk_param,
            entropy_mult=entropy_mult,
            num_design_samples=num_design_samples,
        )

    (loss, log_prob_mean), grads = nnx.value_and_grad(f=_loss, argnums=0, has_aux=True)(policy, critics)
    policy_opt.update(policy, grads)
    return loss, log_prob_mean


def actor_critic(
    rng_key: Array,
    alpha: float,
    policy: RecurrentHistoryGaussPolicy,
    critics: RecurrentHistoryCriticEnsemble,
    targets: RecurrentHistoryCriticEnsemble,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    *,
    num_epochs: int,
    num_sim_envs: int,
    num_time_steps: int,
    num_updates_per_epoch: int,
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
    window_length: int = 0,
    burn_in_length: int = 0,
    callback: Callable | None = None,
) -> RecurrentHistoryGaussPolicy:
    """Risk-sensitive SAC training loop on the BA-MDP, recurrent variant.

    - Warm-up: before the first epoch, run rollouts under the current
      ``policy`` repeatedly until the buffer holds at least
      ``min_buffer_size`` episodes.
    - Per epoch: collect one rollout of ``num_sim_envs`` parallel
      episodes for ``T`` decisions, push them into the buffer, then take
      ``num_updates_per_epoch`` SAC updates (target eval -> critic step
      -> policy step -> entropy step -> polyak step) on freshly sampled
      windows.

    Policy and critics must be pre-constructed by the caller; ``targets``
    should be an independent copy of ``critics`` (e.g.
    ``nnx.clone(critics)``).

    See ``rsed.bamdp.actor_critic.actor_critic`` for the shared argument
    documentation; this variant is the only one that consumes
    ``window_length`` / ``burn_in_length``.

    Returns:
        RecurrentHistoryGaussPolicy
            The trained online policy.
    """
    risk_param = (alpha - 1.0) / alpha

    policy_opt = nnx.Optimizer(policy, optax.adam(policy_lr), wrt=nnx.Param)
    critic_opt = nnx.Optimizer(critics, optax.adam(critic_lr), wrt=nnx.Param)

    obs_dim = dynamics.obs_dim
    design_dim = dynamics.design_dim

    entropy_mult, entropy_target, entropy_opt = init_entropy_state(
        init_value=entropy_mult,
        entropy_lr=entropy_lr,
        design_dim=design_dim,
    )

    buffer = EpisodeBuffer(
        capacity=max_buffer_size,
        num_time_steps=num_time_steps,
        obs_dim=obs_dim,
        design_dim=design_dim,
        window_length=window_length,
        burn_in_length=burn_in_length,
    )

    rng_key, np_sub = random.split(rng_key)
    np_rng = np.random.default_rng(int(random.randint(np_sub, (), 0, 2**31 - 1)))

    while not buffer.ready(min_buffer_size):
        rng_key, sub_key = random.split(rng_key)
        episodes = execute_policy(
            rng_key=sub_key,
            alpha=alpha,
            policy=policy,
            dynamics=dynamics,
            reward_fn=reward_fn,
            num_time_steps=num_time_steps,
            num_sim_envs=num_sim_envs,
        )
        buffer.push(episodes)

    for epoch in range(num_epochs):
        if callback is not None:
            callback(epoch)

        rng_key, sub_key = random.split(rng_key)
        episodes = execute_policy(
            rng_key=sub_key,
            alpha=alpha,
            policy=policy,
            dynamics=dynamics,
            reward_fn=reward_fn,
            num_time_steps=num_time_steps,
            num_sim_envs=num_sim_envs,
        )
        buffer.push(episodes)

        for _ in range(num_updates_per_epoch):
            rng_key, target_key, policy_key = random.split(rng_key, 3)
            batch = buffer.sample(batch_size, np_rng)

            values = compute_td_targets(
                rng_key=target_key,
                batch=batch,
                policy=policy,
                targets=targets,
                discount=discount,
                risk_param=risk_param,
                entropy_mult=entropy_mult.value,
                num_design_samples=num_design_samples,
            )
            _, hidden = update_critic(
                values=values,
                batch=batch,
                critics=critics,
                critic_opt=critic_opt,
                risk_param=risk_param,
            )
            _, log_prob = update_policy(
                rng_key=policy_key,
                batch=batch,
                hidden=hidden,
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

        if entropy_opt is not None:
            entropy_target -= entropy_decay

    if callback is not None:
        callback(num_epochs)

    return policy
