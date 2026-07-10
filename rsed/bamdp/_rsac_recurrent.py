"""Risk-sensitive soft policy-critic on the BA-MDP, recurrent-history variant."""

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
from rsed.bamdp._rsac_core import masked_mean
from rsed.bamdp._rsac_core import soft_value
from rsed.bamdp._rsac_core import train_proposal_epoch
from rsed.bamdp._rsac_core import update_entropy
from rsed.bamdp._rsac_core import update_target
from rsed.buffer import EpisodeBatch
from rsed.buffer import EpisodeBuffer
from rsed.critic import RecurrentCriticEnsemble
from rsed.inference import Cache
from rsed.policy import GaussRecurrentPolicy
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
    policy: GaussRecurrentPolicy,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    num_sim_envs: int,
    stochastic: bool,
    time_index: int,
) -> tuple[Cache, Belief, list[Array], Array]:
    """A single BA-MDP recurrent rollout step (analogue of ``smc_step``).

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
        policy: GaussRecurrentPolicy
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
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    *,
    alpha: float,
    num_time_steps: int,
    num_sim_envs: int,
    stochastic: bool = True,
) -> tuple[Cache, Array, Belief]:
    """Roll out ``num_sim_envs`` parallel BA-MDP episodes under ``policy``.

    Args:
        rng_key: Array
            Random key.
        policy: GaussRecurrentPolicy
            Recurrent Gaussian sampler used at every step.
        dynamics: BeliefDynamics
            Belief-conditioned transition providing ``sample`` /
            ``init_belief`` / ``update_belief``.
        reward_fn: BAMDPReward
            ``reward_fn(alpha, next_obs, belief, obs, design) -> reward``.
        alpha: float
            Sibson robustness parameter threaded into ``dynamics`` and
            ``reward_fn``.
        num_time_steps: int
            Number of time steps per episode (T).
        num_sim_envs: int
            Number of parallel simulation environments (N).
        stochastic: bool
            If ``True``, sample from the policy; otherwise use the mean.

    Returns:
        tuple[Cache, Array, Belief]
            ``cache``: full trajectories after the last step, with
            ``observations`` of shape ``(N, T+1, obs_dim)`` and ``designs``
            of shape ``(N, T, design_dim)`` where ``designs[:, t]`` is the
            design chosen at decision time ``t``. ``rewards``: per-step
            per-env rewards, shape ``(T, N)``. ``beliefs``: per-step
            post-update beliefs, leading shape ``(T, N, ...)``.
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
        return (next_cache, next_belief, next_carry), (reward, next_belief)

    rng_key, belief_key, obs_key, scan_key = random.split(rng_key, 4)

    init_belief = jax.vmap(dynamics.init_belief)(random.split(belief_key, num_sim_envs))
    init_obs = jax.vmap(dynamics.likelihood.init)(random.split(obs_key, num_sim_envs))
    init_carry = policy.reset(num_sim_envs)

    obs_cache = jnp.zeros((num_sim_envs, num_time_steps + 1, dynamics.obs_dim))
    obs_cache = obs_cache.at[:, 0].set(init_obs)
    design_cache = jnp.zeros((num_sim_envs, num_time_steps, dynamics.design_dim))
    init_cache = Cache(observations=obs_cache, designs=design_cache)

    (cache, _, _), (all_rewards, beliefs) = jax.lax.scan(
        f=loop_fn,
        init=(init_cache, init_belief, init_carry),
        xs=(
            random.split(scan_key, num_time_steps),
            jnp.arange(1, num_time_steps + 1, dtype=jnp.int32),
        ),
    )

    return cache, all_rewards, beliefs


def execute_policy(
    rng_key: Array,
    policy: GaussRecurrentPolicy,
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
        policy: GaussRecurrentPolicy
            Recurrent Gaussian sampler used at every step.
        dynamics: BeliefDynamics
            Belief-conditioned transition providing ``sample`` /
            ``init_belief`` / ``update_belief``.
        reward_fn: BAMDPReward
            ``reward_fn(alpha, next_obs, belief, obs, design) -> reward``.
        alpha: float
            Sibson robustness parameter threaded into ``dynamics`` and
            ``reward_fn``.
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
    cache, all_rewards, _ = collect_rollout(
        rng_key=rng_key,
        policy=policy,
        dynamics=dynamics,
        reward_fn=reward_fn,
        alpha=alpha,
        num_time_steps=num_time_steps,
        num_sim_envs=num_sim_envs,
        stochastic=stochastic,
    )
    return {
        "observations": cache.observations,
        "designs": cache.designs,
        "rewards": jnp.swapaxes(all_rewards, 0, 1),
    }


@partial(
    nnx.jit,
    static_argnames=(
        "discount",
        "num_design_samples",
        "risk_param",
    ),
)
def compute_td_targets(
    rng_key: Array,
    batch: EpisodeBatch,
    policy: GaussRecurrentPolicy,
    targets: RecurrentCriticEnsemble,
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
        batch: EpisodeBatch
            Sampled window.
        policy: GaussRecurrentPolicy
            Current online policy. Used to sample next-state designs.
        targets: RecurrentCriticEnsemble
            Target critic ensemble providing the bootstrap Q-values.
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
            TD values in ``T_eta``-space, shape ``(T, N)``.
    """
    target_hidden_states = targets.encode_pathwise(batch.observations, batch.designs)
    policy_hidden_states = policy.encode_pathwise(batch.observations, batch.designs)

    next_target_hidden = target_hidden_states[1:]
    next_policy_hidden = policy_hidden_states[1:]

    next_design_dist, _ = policy.head.dist(next_policy_hidden)
    sampled_next_designs, sampled_next_log_probs = next_design_dist.sample_and_log_prob(
        seed=rng_key, sample_shape=(num_design_samples,)
    )

    q_values = targets.evaluate_batched(next_target_hidden, sampled_next_designs)
    q_min = jnp.min(q_values, axis=0)

    soft_q = q_min - entropy_init_mult * sampled_next_log_probs
    next_value = soft_value(soft_q, risk_param)

    td_values = batch.rewards + discount * batch.continuation * next_value
    return exp_transform(td_values, risk_param)


def critic_loss(
    values: Array,
    batch: EpisodeBatch,
    critics: RecurrentCriticEnsemble,
    risk_param: float,
) -> tuple[Array, Array]:
    """MSE in ``T_eta``-space between per-head Q and shared values.

    Args:
        values: Array
            Pre-computed TD values in ``T_eta``-space, shape ``(T, N)``.
        batch: EpisodeBatch
            Sampled window.
        critics: RecurrentCriticEnsemble
            Online critic ensemble.
        risk_param: float
            Risk parameter.

    Returns:
        tuple[Array, Array]
            ``(loss, stop_gradient(current_hidden))``. The hidden states
            have shape ``(T, N, hidden_dim)`` and are reused by the policy
            update to skip a second critic GRU scan.
    """
    critic_hidden = critics.encode_pathwise(batch.observations, batch.designs)
    current_hidden = critic_hidden[:-1]
    current_designs = batch.designs[1:]

    q_values = critics.evaluate(current_hidden, current_designs)
    q_transformed = exp_transform(q_values, risk_param)
    squared_errors = (q_transformed - values[None, :, :]) ** 2

    loss = masked_mean(squared_errors, batch.loss_mask)
    return loss, jax.lax.stop_gradient(current_hidden)


def policy_loss(
    rng_key: Array,
    batch: EpisodeBatch,
    hidden: Array,  # critic_hidden
    policy: GaussRecurrentPolicy,
    critics: RecurrentCriticEnsemble,
    *,
    risk_param: float,
    entropy_init_mult: Array,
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
        policy: GaussRecurrentPolicy
            Online policy whose parameters receive the gradient.
        critics: RecurrentCriticEnsemble
            Online critic ensemble (post-update; treated as constant
            w.r.t. its own params via ``argnums=0`` in the calling
            ``value_and_grad``).
        risk_param: float
            Risk parameter.
        entropy_init_mult: Array
            SAC entropy coefficient (scalar).
        num_design_samples: int
            Number of design samples per state (M).

    Returns:
        tuple[Array, Array]
            ``(loss, log_prob_mean)`` — scalar policy loss and the masked
            mean log-probability of the sampled designs, used by the
            entropy update.
    """
    policy_hidden = policy.encode_pathwise(batch.observations, batch.designs)
    current_policy_hidden = policy_hidden[:-1]

    design_dist, _ = policy.head.dist(current_policy_hidden)
    sampled_designs, sampled_log_probs = design_dist.sample_and_log_prob(
        seed=rng_key, sample_shape=(num_design_samples,)
    )

    q_values = critics.evaluate_batched(hidden, sampled_designs)
    q_min = jnp.min(q_values, axis=0)

    soft_q = q_min - entropy_init_mult * sampled_log_probs
    loss = -masked_mean(exp_transform(soft_q, risk_param), batch.loss_mask)
    log_prob_mean = masked_mean(sampled_log_probs, batch.loss_mask)
    return loss, log_prob_mean


@partial(nnx.jit, static_argnames=("risk_param",))
def update_critic(
    values: Array,
    batch: EpisodeBatch,
    critics: RecurrentCriticEnsemble,
    critic_opt: nnx.Optimizer,
    *,
    risk_param: float,
) -> tuple[Array, Array]:
    """One critic gradient step.

    Args:
        values: Array
            Pre-computed TD values in ``T_eta``-space, shape ``(T, N)``.
        batch: EpisodeBatch
            Sampled window.
        critics: RecurrentCriticEnsemble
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
    batch: EpisodeBatch,
    hidden: Array,
    policy: GaussRecurrentPolicy,
    policy_opt: nnx.Optimizer,
    critics: RecurrentCriticEnsemble,
    *,
    risk_param: float,
    entropy_init_mult: Array,
    num_design_samples: int,
) -> tuple[Array, Array]:
    """One policy gradient step using the post-update critic.

    Args:
        rng_key: Array
            Random key for design sampling.
        batch: EpisodeBatch
            Sampled window.
        hidden: Array
            Stop-gradient'd critic hidden states from the critic
            update, shape ``(T, N, hidden_dim)``.
        policy: GaussRecurrentPolicy
            Online policy, mutated in place.
        policy_opt: nnx.Optimizer
            Optimizer wrapping ``policy``.
        critics: RecurrentCriticEnsemble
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
    policy: GaussRecurrentPolicy,
    critics: RecurrentCriticEnsemble,
    targets: RecurrentCriticEnsemble,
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
) -> GaussRecurrentPolicy:
    """Risk-sensitive SAC training loop on the BA-MDP, recurrent variant.

    Returns:
        GaussRecurrentPolicy
            The trained online policy.
    """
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

    buffer = EpisodeBuffer(
        capacity=max_buffer_size,
        num_time_steps=num_time_steps,
        obs_dim=obs_dim,
        design_dim=design_dim,
        window_length=window_length,
        burn_in_length=burn_in_length,
    )
    buf_state = buffer.init()

    while not bool(buffer.ready(buf_state, min_buffer_size)):
        rng_key, sub_key = random.split(rng_key)
        episodes = execute_policy(
            rng_key=sub_key,
            policy=policy,
            dynamics=dynamics,
            reward_fn=reward_fn,
            alpha=alpha,
            num_time_steps=num_time_steps,
            num_sim_envs=num_sim_envs,
        )
        buf_state = buffer.insert(buf_state, episodes)

    for epoch in range(num_epochs):
        if callback is not None:
            callback(epoch)

        rng_key, sub_key = random.split(rng_key)
        cache, rewards, beliefs = collect_rollout(
            rng_key=sub_key,
            policy=policy,
            dynamics=dynamics,
            reward_fn=reward_fn,
            alpha=alpha,
            num_time_steps=num_time_steps,
            num_sim_envs=num_sim_envs,
        )
        episodes = {
            "observations": cache.observations,
            "designs": cache.designs,
            "rewards": jnp.swapaxes(rewards, 0, 1),
        }
        buf_state = buffer.insert(buf_state, episodes)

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
                policy_opt=policy_opt,
                critics=critics,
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
