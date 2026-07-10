"""Risk-sensitive soft policy-critic on the BA-MDP, pooling-history variant."""

from __future__ import annotations

from functools import partial
from typing import Callable

from flax import nnx
import jax
from jax import Array
from jax import random
import jax.numpy as jnp

from rsed.bamdp._rsac_core import exp_transform
from rsed.bamdp._rsac_core import init_entropy_state
from rsed.bamdp._rsac_core import init_proposal_state
from rsed.bamdp._rsac_core import make_optimizer
from rsed.bamdp._rsac_core import soft_value
from rsed.bamdp._rsac_core import train_proposal_epoch
from rsed.bamdp._rsac_core import update_entropy
from rsed.bamdp._rsac_core import update_target
from rsed.buffer import PoolingBatch
from rsed.buffer import PoolingBuffer
from rsed.critic import PoolingCriticEnsemble
from rsed.inference import Cache
from rsed.policy import GaussPoolingPolicy
from rsed.types import BAMDPReward
from rsed.types import Belief
from rsed.types import BeliefDynamics


def step_policy(
    rng_key: Array,
    cache: Cache,
    belief: Belief,
    *,
    alpha: float,
    policy: GaussPoolingPolicy,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    num_sim_envs: int,
    num_time_steps: int,
    stochastic: bool,
    time_index: int,
) -> tuple[Cache, Belief, PoolingBatch]:
    """A single BA-MDP rollout step (analogue of ``smc_step``).

    Args:
        rng_key: Array
            Random key.
        cache: Cache
            Trajectory caches at the start of the step.
        belief: Belief
            Per-env belief at the start of the step.
        alpha: float
            Sibson robustness parameter threaded into ``dynamics`` and
            ``reward_fn``.
        policy: GaussPoolingPolicy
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
        tuple[Cache, Belief, PoolingBatch]
            Updated cache, updated belief, and the per-step transition
            row consumed by ``PoolingBuffer``.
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
    transition = PoolingBatch(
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
def collect_rollout(
    rng_key: Array,
    alpha: float,
    policy: GaussPoolingPolicy,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    num_time_steps: int,
    num_sim_envs: int,
    stochastic: bool = True,
) -> tuple[Cache, PoolingBatch, Belief]:
    """Roll ``num_sim_envs`` parallel envs out for ``num_time_steps`` decisions.

    Args:
        rng_key: Array
            Random key.
        policy: GaussPoolingPolicy
            Set-encoder Gaussian policy.
        dynamics: BeliefDynamics
            Belief-conditioned transition.
        reward_fn: BAMDPReward
            Per-step reward.
        alpha: float
            Sibson robustness parameter threaded into ``dynamics`` and
            ``reward_fn``.
        num_time_steps: int
            Episode horizon ``T``.
        num_sim_envs: int
            Parallel envs ``N``.
        stochastic: bool
            If ``True``, sample from the policy; otherwise use the mean.

    Returns:
        tuple[Cache, PoolingBatch, Belief]
            ``final_cache``: full obs / design trajectories after the last
            step. ``transitions``: stacked per-step ``PoolingBatch`` rows
            with leading shape ``(num_time_steps, num_sim_envs, ...)``.
            ``beliefs``: per-step post-update beliefs, leading shape
            ``(num_time_steps, num_sim_envs, ...)``.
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
        return (next_cache, next_belief), (transition, next_belief)

    rng_key, belief_key, obs_key, scan_key = random.split(rng_key, 4)

    init_belief = jax.vmap(dynamics.init_belief)(random.split(belief_key, num_sim_envs))
    init_obs = jax.vmap(dynamics.likelihood.init)(random.split(obs_key, num_sim_envs))

    design_cache = jnp.zeros((num_sim_envs, num_time_steps, dynamics.design_dim))
    obs_cache = jnp.zeros((num_sim_envs, num_time_steps + 1, dynamics.obs_dim))
    obs_cache = obs_cache.at[:, 0].set(init_obs)
    init_cache = Cache(observations=obs_cache, designs=design_cache)

    (cache, _), (transitions, beliefs) = jax.lax.scan(
        f=loop_fn,
        init=(init_cache, init_belief),
        xs=(
            random.split(scan_key, num_time_steps),
            jnp.arange(1, num_time_steps + 1, dtype=jnp.int32),
        ),
    )

    return cache, transitions, beliefs


def execute_policy(
    rng_key: Array,
    policy: GaussPoolingPolicy,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    *,
    alpha: float,
    num_time_steps: int,
    num_sim_envs: int,
    stochastic: bool = True,
) -> dict:
    """Eval-only rollout, dict layout for symmetry with the other variants.

    Args:
        rng_key: Array
            Random key.
        policy: GaussPoolingPolicy
            Set-encoder Gaussian policy.
        dynamics: BeliefDynamics
            Belief-conditioned transition.
        reward_fn: BAMDPReward
            Per-step reward.
        alpha: float
            Sibson robustness parameter.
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
    cache, transitions, _ = collect_rollout(
        rng_key=rng_key,
        alpha=alpha,
        policy=policy,
        dynamics=dynamics,
        reward_fn=reward_fn,
        num_sim_envs=num_sim_envs,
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
def compute_td_targets(
    rng_key: Array,
    batch: PoolingBatch,
    policy: GaussPoolingPolicy,
    targets: PoolingCriticEnsemble,
    *,
    discount: float,
    risk_param: float,
    entropy_init_mult: Array,
    num_design_samples: int,
) -> Array:
    """Risk-sensitive TD values in ``T_eta``-space, per transition.

    Args:
        rng_key: Array
            Random key for sampling next designs.
        batch: PoolingBatch
            Sampled transitions.
        policy: GaussPoolingPolicy
            Current online policy. Used to sample next-state designs.
        targets: PoolingCriticEnsemble
            Target critic ensemble, evaluated at the next state.
        discount: float
            Reward discount.
        risk_param: float
            Risk parameter.
        entropy_init_mult: Array
            SAC entropy coefficient (scalar).
        num_design_samples: int
            Number of design samples per state for the risk-sensitive
            soft value estimate (M).

    Returns:
        Array
            TD values in ``T_eta``-space, shape ``(B,)``.
    """
    next_policy_hidden = policy.encode(
        observations=batch.observations,
        designs=batch.designs,
        mask=batch.next_mask,
    )
    next_design_dist, _ = policy.head.dist(next_policy_hidden)
    (
        sampled_next_designs,
        sampled_next_log_probs,
    ) = next_design_dist.sample_and_log_prob(
        seed=rng_key,
        sample_shape=(num_design_samples,),
    )

    next_target_hidden = targets.encode(
        observations=batch.observations,
        designs=batch.designs,
        mask=batch.next_mask,
    )
    q_values = targets.evaluate_batched(hidden=next_target_hidden, designs=sampled_next_designs)
    q_min = jnp.min(q_values, axis=0)

    soft_q = q_min - entropy_init_mult * sampled_next_log_probs
    next_value = soft_value(soft_q, risk_param)

    td_values = batch.reward + discount * (1.0 - batch.terminal) * next_value
    return exp_transform(td_values, risk_param)


def critic_loss(
    values: Array,
    batch: PoolingBatch,
    critics: PoolingCriticEnsemble,
    risk_param: float,
) -> tuple[Array, Array]:
    """MSE in ``T_eta``-space between per-head Q and shared values.

    Args:
        values: Array
            Pre-computed TD values in ``T_eta``-space, shape ``(B,)``.
        batch: PoolingBatch
            Sampled transitions.
        critics: PoolingCriticEnsemble
            Online critic ensemble.
        risk_param: float
            Risk parameter.

    Returns:
        tuple[Array, Array]
            ``(loss, stop_gradient(current_hidden))``. The pooled hidden
            states, shape ``(B, hidden_dim)``, are reused by the policy
            update to skip a second critic encode.
    """
    current_hidden = critics.encode(
        observations=batch.observations,
        designs=batch.designs,
        mask=batch.mask,
    )
    current_design = jnp.sum((batch.next_mask - batch.mask)[..., None] * batch.designs, axis=-2)
    q_values = critics.evaluate(hidden=current_hidden, design=current_design)
    q_transformed = exp_transform(q_values, risk_param)
    squared_errors = (q_transformed - values[None, :]) ** 2
    loss = jnp.mean(squared_errors)
    return loss, jax.lax.stop_gradient(current_hidden)


def policy_loss(
    rng_key: Array,
    batch: PoolingBatch,
    hidden: Array,
    policy: GaussPoolingPolicy,
    critics: PoolingCriticEnsemble,
    *,
    risk_param: float,
    entropy_init_mult: Array,
    num_design_samples: int,
) -> tuple[Array, Array]:
    """Risk-sensitive SAC policy loss, evaluated at fresh policy samples.

    Args:
        rng_key: Array
            Random key for design sampling.
        batch: PoolingBatch
            Sampled transitions.
        hidden: Array
            Stop-gradient'd critic hidden states from the preceding
            ``critic_loss`` forward, shape ``(B, hidden_dim)``.
        policy: GaussPoolingPolicy
            Online policy whose parameters receive the gradient.
        critics: PoolingCriticEnsemble
            Online critic ensemble (post-update; treated as constant w.r.t.
            its own params via ``argnums=0`` in the calling
            ``value_and_grad``).
        risk_param: float
            Risk parameter.
        entropy_init_mult: Array
            SAC entropy coefficient (scalar).
        num_design_samples: int
            Number of design samples per state (M).

    Returns:
        tuple[Array, Array]
            ``(loss, log_prob_mean)`` — scalar policy loss and the mean
            log-probability of the sampled designs, used by the entropy
            update.
    """
    current_policy_hidden = policy.encode(
        observations=batch.observations,
        designs=batch.designs,
        mask=batch.mask,
    )
    design_dist, _ = policy.head.dist(current_policy_hidden)
    sampled_designs, sampled_log_probs = design_dist.sample_and_log_prob(
        seed=rng_key, sample_shape=(num_design_samples,)
    )

    q_values = critics.evaluate_batched(hidden=hidden, designs=sampled_designs)
    q_min = jnp.min(q_values, axis=0)

    soft_q = q_min - entropy_init_mult * sampled_log_probs
    loss = -jnp.mean(exp_transform(soft_q, risk_param))
    log_prob_mean = jnp.mean(sampled_log_probs)
    return loss, log_prob_mean


@partial(nnx.jit, static_argnames=("risk_param",))
def update_critic(
    values: Array,
    batch: PoolingBatch,
    critics: PoolingCriticEnsemble,
    critic_opt: nnx.Optimizer,
    *,
    risk_param: float,
) -> tuple[Array, Array]:
    """One critic gradient step.

    Args:
        values: Array
            Pre-computed TD values in ``T_eta``-space, shape ``(B,)``.
        batch: PoolingBatch
            Sampled transitions.
        critics: PoolingCriticEnsemble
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
        return critic_loss(
            values=values,
            batch=batch,
            critics=_critics,
            risk_param=risk_param,
        )

    (loss, hidden), grads = nnx.value_and_grad(_loss, has_aux=True)(critics)
    critic_opt.update(critics, grads)
    return loss, hidden


@partial(
    nnx.jit,
    static_argnames=("risk_param", "num_design_samples"),
)
def update_policy(
    rng_key: Array,
    batch: PoolingBatch,
    hidden: Array,
    policy: GaussPoolingPolicy,
    policy_opt: nnx.Optimizer,
    critics: PoolingCriticEnsemble,
    *,
    risk_param: float,
    entropy_init_mult: Array,
    num_design_samples: int,
) -> tuple[Array, Array]:
    """One policy gradient step using the post-update critic.

    Args:
        rng_key: Array
            Random key for design sampling.
        batch: PoolingBatch
            Sampled transitions.
        hidden: Array
            Stop-gradient'd critic hidden states from the critic update,
            shape ``(B, hidden_dim)``.
        policy: GaussPoolingPolicy
            Online policy, mutated in place.
        policy_opt: nnx.Optimizer
            Optimizer wrapping ``policy``.
        critics: PoolingCriticEnsemble
            Online critic ensemble (held constant in this update).
        risk_param: float
            Risk parameter.
        entropy_init_mult: Array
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
            entropy_init_mult=entropy_init_mult,
            num_design_samples=num_design_samples,
        )

    (loss, log_prob_mean), grads = nnx.value_and_grad(f=_loss, argnums=0, has_aux=True)(policy, critics)
    policy_opt.update(policy, grads)
    return loss, log_prob_mean


def actor_critic(
    rng_key: Array,
    policy: GaussPoolingPolicy,
    critics: PoolingCriticEnsemble,
    targets: PoolingCriticEnsemble,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    *,
    alpha: float,
    discount: float = 0.99,
    entropy_init_mult: float = 1.0,
    num_time_steps: int,
    num_sim_envs: int,
    max_buffer_size: int,
    min_buffer_size: int,
    window_length: int = 0,
    burn_in_length: int = 0,
    num_epochs: int,
    num_updates: int,
    batch_size: int,
    num_design_samples: int,
    policy_learning_rate: float = 3e-4,
    critic_learning_rate: float = 3e-4,
    polyak_learning_rate: float = 0.005,
    entropy_learning_rate: float | None = 3e-4,
    entropy_decay_rate: float = 0.0,
    max_gradient_norm: float | None = None,
    proposal_learning_rate: float = 3e-4,
    proposal_batch_size: int | None = None,
    callback: Callable | None = None,
) -> GaussPoolingPolicy:
    """Risk-sensitive SAC training loop on the BA-MDP, pooled variant.

    Returns:
        GaussPoolingPolicy
            The trained online policy.
    """
    if window_length != 0 or burn_in_length != 0:
        raise ValueError("window_length / burn_in_length are only supported by the recurrent-history variant.")

    risk_param = (alpha - 1.0) / alpha

    policy_opt = make_optimizer(policy, policy_learning_rate, max_gradient_norm)
    critic_opt = make_optimizer(critics, critic_learning_rate, max_gradient_norm)

    obs_dim = dynamics.obs_dim
    design_dim = dynamics.design_dim

    entropy_init_mult, entropy_target, entropy_opt = init_entropy_state(
        init_value=entropy_init_mult,
        entropy_learning_rate=entropy_learning_rate,
        design_dim=design_dim,
        max_gradient_norm=max_gradient_norm,
    )

    proposal_state = init_proposal_state(
        dynamics=dynamics,
        proposal_learning_rate=proposal_learning_rate,
        proposal_batch_size=proposal_batch_size,
        default_batch_size=batch_size,
        max_gradient_norm=max_gradient_norm,
    )

    buffer = PoolingBuffer(
        obs_dim=obs_dim,
        design_dim=design_dim,
        num_time_steps=num_time_steps,
        capacity=max_buffer_size * num_time_steps,
    )
    buf_state = buffer.init()

    while not bool(buffer.ready(buf_state, min_buffer_size * num_time_steps)):
        rng_key, rollout_key = random.split(rng_key)
        _, transitions, _ = collect_rollout(
            rng_key=rollout_key,
            alpha=alpha,
            policy=policy,
            dynamics=dynamics,
            reward_fn=reward_fn,
            num_sim_envs=num_sim_envs,
            num_time_steps=num_time_steps,
        )
        flat = jax.tree.map(lambda x: x.reshape(-1, *x.shape[2:]), transitions)
        buf_state = buffer.insert(buf_state, flat)

    for epoch in range(num_epochs):
        if callback is not None:
            callback(epoch)

        rng_key, rollout_key = random.split(rng_key)
        cache, transitions, beliefs = collect_rollout(
            rng_key=rollout_key,
            alpha=alpha,
            policy=policy,
            dynamics=dynamics,
            reward_fn=reward_fn,
            num_sim_envs=num_sim_envs,
            num_time_steps=num_time_steps,
        )
        flat = jax.tree.map(lambda x: x.reshape(-1, *x.shape[2:]), transitions)
        buf_state = buffer.insert(buf_state, flat)

        if proposal_state is not None:
            rng_key, proposal_key = random.split(rng_key)
            train_proposal_epoch(proposal_key, proposal_state, beliefs, cache.observations, cache.designs)

        for _ in range(num_updates):
            rng_key, sample_key, target_key, policy_key = random.split(rng_key, 4)
            batch = buffer.sample(buf_state, sample_key, batch_size)
            values = compute_td_targets(
                rng_key=target_key,
                batch=batch,
                policy=policy,
                targets=targets,
                discount=discount,
                risk_param=risk_param,
                entropy_init_mult=entropy_init_mult.value,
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
                critics=critics,
                policy_opt=policy_opt,
                risk_param=risk_param,
                entropy_init_mult=entropy_init_mult.value,
                num_design_samples=num_design_samples,
            )
            if entropy_opt is not None:
                update_entropy(
                    entropy_init_mult=entropy_init_mult,
                    entropy_opt=entropy_opt,
                    entropy_target=entropy_target,
                    log_prob=log_prob,
                )
            update_target(targets, critics, polyak_learning_rate)

        if entropy_opt is not None:
            entropy_target -= entropy_decay_rate

    if callback is not None:
        callback(num_epochs)

    return policy
