"""Risk-sensitive soft policy-critic on the BA-MDP, belief-conditioned variant."""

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
from rsed.buffer import BeliefBatch
from rsed.buffer import BeliefBuffer
from rsed.critic import SetCriticEnsemble
from rsed.policy import GaussSetPolicy
from rsed.types import BAMDPReward
from rsed.types import Belief
from rsed.types import BeliefDynamics


def _step_base(
    rng_key: Array,
    alpha: float,
    policy: GaussSetPolicy,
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

    Args:
        rng_key: Array
            Random key.
        alpha: float
            Sibson robustness parameter threaded into ``dynamics`` and
            ``reward_fn``.
        policy: GaussSetPolicy
            Belief-conditioned Gaussian policy.
        dynamics: BeliefDynamics
            Belief-conditioned transition.
        reward_fn: BAMDPReward
            Per-step reward.
        belief: Belief
            Per-env belief at the current decision time.
        observation: Array
            Observation entering the current decision time, shape
            ``(N, obs_dim)``.
        obs_cache: Array
            Episode observation cache, shape ``(N, T + 1, obs_dim)``.
        design_cache: Array
            Episode design cache, shape ``(N, T, design_dim)``.
        time_idx: Array
            0-indexed decision time of this step.
        num_sim_envs: int
            Parallel simulation environments ``N``.
        num_time_steps: int
            Episode horizon ``T``.
        stochastic: bool
            If ``True``, sample from the policy; otherwise use the mean.

    Returns:
        tuple[BeliefBatch, Array, Array]
            The freshly-taken transition row plus the updated
            ``(obs_cache, design_cache)``.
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
    rng_key: Array,
    alpha: float,
    policy: GaussSetPolicy,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    num_sim_envs: int,
    num_time_steps: int,
    stochastic: bool = True,
) -> tuple[BeliefBatch, Array, Array, Array]:
    """Initialise a fresh episode and take the first step.

    Args:
        rng_key: Array
            Random key.
        policy: GaussSetPolicy
            Belief-conditioned Gaussian policy.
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
            Parallel simulation environments ``N``.
        stochastic: bool
            If ``True``, sample from the policy; otherwise use the mean.

    Returns:
        tuple[BeliefBatch, Array, Array, Array]
            The first transition row, the initialised
            ``(obs_cache, design_cache)``, and ``time_idx = 0``.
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
    rng_key: Array,
    alpha: float,
    policy: GaussSetPolicy,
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

    Args:
        rng_key: Array
            Random key.
        alpha: float
            Sibson robustness parameter threaded into ``dynamics`` and
            ``reward_fn``.
        policy: GaussSetPolicy
            Belief-conditioned Gaussian policy.
        dynamics: BeliefDynamics
            Belief-conditioned transition.
        reward_fn: BAMDPReward
            Per-step reward.
        batch: BeliefBatch
            Transition emitted by the previous step; ``batch.terminal``
            routes between the in-episode step and the reset.
        obs_cache: Array
            Episode observation cache, shape ``(N, T + 1, obs_dim)``.
        design_cache: Array
            Episode design cache, shape ``(N, T, design_dim)``.
        time_idx: Array
            0-indexed decision time of the previous step.
        num_sim_envs: int
            Parallel simulation environments ``N``.
        num_time_steps: int
            Episode horizon ``T``.
        stochastic: bool
            If ``True``, sample from the policy; otherwise use the mean.

    Returns:
        tuple[BeliefBatch, Array, Array, Array]
            The new transition row, the updated
            ``(obs_cache, design_cache)``, and the new ``time_idx``.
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
    static_argnames=("reward_fn", "alpha", "num_time_steps", "num_sim_envs", "stochastic"),
)
def execute_policy(
    rng_key: Array,
    policy: GaussSetPolicy,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    *,
    alpha: float,
    num_time_steps: int,
    num_sim_envs: int,
    stochastic: bool = True,
) -> dict:
    """Eval-only rollout — ``init_episode`` then ``lax.scan(step_episode)``.

    Args:
        rng_key: Array
            Random key.
        policy: GaussSetPolicy
            Belief-conditioned Gaussian policy.
        dynamics: BeliefDynamics
            Belief-conditioned transition.
        reward_fn: BAMDPReward
            ``reward_fn(alpha, next_obs, belief, obs, design) -> reward``.
        alpha: float
            Sibson robustness parameter.
        num_time_steps: int
            Episode horizon T.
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
    rng_key, init_key, scan_key = random.split(rng_key, 3)
    init_batch, init_obs_cache, init_design_cache, init_time_idx = init_episode(
        rng_key=init_key,
        policy=policy,
        dynamics=dynamics,
        reward_fn=reward_fn,
        alpha=alpha,
        num_sim_envs=num_sim_envs,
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
            num_sim_envs=num_sim_envs,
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

    return {
        "observations": final_obs_cache,
        "designs": jnp.swapaxes(designs_per_step, 0, 1),
        "rewards": jnp.swapaxes(rewards_per_step, 0, 1),
    }


@partial(
    nnx.jit,
    static_argnames=("discount", "num_design_samples", "risk_param"),
)
def compute_td_targets(
    rng_key: Array,
    batch: BeliefBatch,
    policy: GaussSetPolicy,
    targets: SetCriticEnsemble,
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
        batch: BeliefBatch
            Sampled flat-transition batch.
        policy: GaussSetPolicy
            Current online policy. Used to sample next-state designs.
        targets: SetCriticEnsemble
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
            TD values in ``T_eta``-space, shape ``(B,)``.
    """
    next_target_hidden = targets.encode(batch.next_belief, batch.next_observation)
    next_policy_hidden = policy.encode(batch.next_belief, batch.next_observation)

    next_design_dist, _ = policy.head.dist(next_policy_hidden)
    sampled_next_designs, sampled_next_log_probs = next_design_dist.sample_and_log_prob(
        seed=rng_key, sample_shape=(num_design_samples,)
    )

    q_values = targets.evaluate_batched(next_target_hidden, sampled_next_designs)
    q_min = jnp.min(q_values, axis=0)

    soft_q = q_min - entropy_init_mult * sampled_next_log_probs
    next_value = soft_value(soft_q, risk_param)

    td_values = batch.reward + discount * (1.0 - batch.terminal) * next_value
    return exp_transform(td_values, risk_param)


def critic_loss(
    values: Array,
    batch: BeliefBatch,
    critics: SetCriticEnsemble,
    risk_param: float,
) -> tuple[Array, Array]:
    """MSE in ``T_eta``-space between per-head Q and shared values.

    Args:
        values: Array
            Pre-computed TD values in ``T_eta``-space, shape ``(B,)``.
        batch: BeliefBatch
            Sampled flat-transition batch.
        critics: SetCriticEnsemble
            Online critic ensemble.
        risk_param: float
            Risk parameter.

    Returns:
        tuple[Array, Array]
            ``(loss, stop_gradient(current_hidden))``. The belief hidden
            states, shape ``(B, hidden_dim)``, are reused by the policy
            update to skip a second critic encode.
    """
    current_hidden = critics.encode(batch.belief, batch.observation)
    q_values = critics.evaluate(current_hidden, batch.design)
    q_transformed = exp_transform(q_values, risk_param)
    squared_errors = (q_transformed - values[None, :]) ** 2
    loss = jnp.mean(squared_errors)
    return loss, jax.lax.stop_gradient(current_hidden)


def policy_loss(
    rng_key: Array,
    batch: BeliefBatch,
    hidden: Array,
    policy: GaussSetPolicy,
    critics: SetCriticEnsemble,
    *,
    risk_param: float,
    entropy_init_mult: Array,
    num_design_samples: int,
) -> tuple[Array, Array]:
    """Risk-sensitive SAC policy loss, evaluated at fresh policy samples.

    Args:
        rng_key: Array
            Random key for design sampling.
        batch: BeliefBatch
            Sampled flat-transition batch.
        hidden: Array
            Stop-gradient'd critic hidden states from the preceding
            ``critic_loss`` forward, shape ``(B, hidden_dim)``.
        policy: GaussSetPolicy
            Online policy whose parameters receive the gradient.
        critics: SetCriticEnsemble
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
            ``(loss, log_prob_mean)`` — scalar policy loss and the mean
            log-probability of the sampled designs, used by the entropy
            update.
    """
    current_policy_hidden = policy.encode(batch.belief, batch.observation)
    design_dist, _ = policy.head.dist(current_policy_hidden)
    sampled_designs, sampled_log_probs = design_dist.sample_and_log_prob(
        seed=rng_key, sample_shape=(num_design_samples,)
    )

    q_values = critics.evaluate_batched(hidden, sampled_designs)
    q_min = jnp.min(q_values, axis=0)

    soft_q = q_min - entropy_init_mult * sampled_log_probs
    loss = -jnp.mean(exp_transform(soft_q, risk_param))
    log_prob_mean = jnp.mean(sampled_log_probs)
    return loss, log_prob_mean


@partial(nnx.jit, static_argnames=("risk_param",))
def update_critic(
    values: Array,
    batch: BeliefBatch,
    critics: SetCriticEnsemble,
    critic_opt: nnx.Optimizer,
    *,
    risk_param: float,
) -> tuple[Array, Array]:
    """One critic gradient step.

    Args:
        values: Array
            Pre-computed TD values in ``T_eta``-space, shape ``(B,)``.
        batch: BeliefBatch
            Sampled flat-transition batch.
        critics: SetCriticEnsemble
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
    batch: BeliefBatch,
    hidden: Array,
    policy: GaussSetPolicy,
    policy_opt: nnx.Optimizer,
    critics: SetCriticEnsemble,
    *,
    risk_param: float,
    entropy_init_mult: Array,
    num_design_samples: int,
) -> tuple[Array, Array]:
    """One policy gradient step using the post-update critic.

    Args:
        rng_key: Array
            Random key for design sampling.
        batch: BeliefBatch
            Sampled flat-transition batch.
        hidden: Array
            Stop-gradient'd critic hidden states from the critic update,
            shape ``(B, hidden_dim)``.
        policy: GaussSetPolicy
            Online policy, mutated in place.
        policy_opt: nnx.Optimizer
            Optimizer wrapping ``policy``.
        critics: SetCriticEnsemble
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
    policy: GaussSetPolicy,
    critics: SetCriticEnsemble,
    targets: SetCriticEnsemble,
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
) -> GaussSetPolicy:
    """Risk-sensitive SAC training loop on the BA-MDP, belief variant.

    Returns:
        GaussSetPolicy
            The trained online policy.
    """
    if window_length != 0 or burn_in_length != 0:
        raise ValueError("window_length / burn_in_length are only supported by the recurrent-history variant.")
    if num_updates < num_time_steps or num_updates % num_time_steps != 0:
        raise ValueError(
            "the belief variant interleaves the epoch's gradient updates with its "
            f"{num_time_steps} env steps; num_updates ({num_updates}) "
            "must be a positive multiple of num_time_steps."
        )
    num_updates_per_step = num_updates // num_time_steps

    risk_param = (alpha - 1.0) / alpha

    step_episode_jit = nnx.jit(
        step_episode,
        static_argnames=("reward_fn", "alpha", "num_sim_envs", "num_time_steps", "stochastic"),
    )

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

    rng_key, template_key = random.split(rng_key)
    belief_template = dynamics.init_belief(template_key)

    buffer = BeliefBuffer(
        capacity=max_buffer_size * num_time_steps,
        obs_dim=obs_dim,
        design_dim=design_dim,
        belief_template=belief_template,
    )
    buf_state = buffer.init()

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
    buf_state = buffer.insert(buf_state, batch)

    while not bool(buffer.ready(buf_state, min_buffer_size * num_time_steps)):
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
        buf_state = buffer.insert(buf_state, batch)

    for epoch in range(num_epochs):
        if callback is not None:
            callback(epoch)

        belief_list = None
        if proposal_state is not None:
            # Proposal training needs one clean episode's (belief, history) rows,
            # so force a fresh episode at the start of the epoch: the collected
            # beliefs and the final obs/design caches then align (mask by step).
            belief_list = []
            batch = batch._replace(terminal=jnp.ones_like(batch.terminal))

        for _ in range(num_time_steps):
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
            buf_state = buffer.insert(buf_state, batch)
            if belief_list is not None:
                belief_list.append(batch.next_belief)

            for _ in range(num_updates_per_step):
                rng_key, sample_key, target_key, policy_key = random.split(rng_key, 4)
                sampled = buffer.sample(buf_state, sample_key, batch_size)
                values = compute_td_targets(
                    rng_key=target_key,
                    batch=sampled,
                    policy=policy,
                    targets=targets,
                    discount=discount,
                    risk_param=risk_param,
                    entropy_init_mult=entropy_init_mult.value,
                    num_design_samples=num_design_samples,
                )
                _, hidden = update_critic(
                    values=values,
                    batch=sampled,
                    critics=critics,
                    critic_opt=critic_opt,
                    risk_param=risk_param,
                )
                _, log_prob = update_policy(
                    rng_key=policy_key,
                    batch=sampled,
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

        if proposal_state is not None:
            belief_seq = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *belief_list)
            rng_key, proposal_key = random.split(rng_key)
            train_proposal_epoch(proposal_key, proposal_state, belief_seq, obs_cache, design_cache)

        if entropy_opt is not None:
            entropy_target -= entropy_decay_rate

    if callback is not None:
        callback(num_epochs)

    return policy
