"""Risk-sensitive SAC on the BA-MDP with a recurrent-history policy and critic."""

from __future__ import annotations

from functools import partial
from typing import Callable

import jax
import jax.numpy as jnp
from flax import nnx
from jax import Array
from jax import random

from robayesed.bamdp._rsac_core import entropy_loss
from robayesed.bamdp._rsac_core import init_critic_state
from robayesed.bamdp._rsac_core import init_entropy_state
from robayesed.bamdp._rsac_core import init_policy_state
from robayesed.bamdp._rsac_core import init_proposal_state
from robayesed.bamdp._rsac_core import make_warmup_policy
from robayesed.bamdp._rsac_core import update_proposal
from robayesed.bamdp._rsac_core import update_target
from robayesed.bamdp.schedules import EntropySchedule
from robayesed.bamdp.schedules import entropy_schedule_value
from robayesed.bamdp.schedules import validate_update_schedule
from robayesed.bamdp.types import CriticState
from robayesed.bamdp.types import EntropyState
from robayesed.bamdp.types import PolicyState
from robayesed.buffer import ReplayBuffer
from robayesed.buffer import WindowBatch
from robayesed.critic.recurrent import RecurrentCriticEnsemble
from robayesed.numerics import exponential_mean
from robayesed.numerics import exponential_mse
from robayesed.numerics import masked_mean
from robayesed.numerics import soft_value
from robayesed.policy.recurrent import GaussRecurrentPolicy
from robayesed.policy.recurrent import UniformRecurrentPolicy
from robayesed.types import BAMDPReward
from robayesed.types import BeliefDynamics
from robayesed.types import Cache
from robayesed.types import Rollout
from robayesed.utils import prepend_tree
from robayesed.utils import tree_buffer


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
    policy: GaussRecurrentPolicy | UniformRecurrentPolicy,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    *,
    alpha: float,
    slew_rate: float = 0.0,
    num_time_steps: int,
    num_sim_envs: int,
    stochastic: bool = True,
) -> Rollout:
    """Roll ``num_sim_envs`` parallel envs out for ``num_time_steps`` decisions.

    Args:
        rng_key: Array
            Random key.
        policy: GaussRecurrentPolicy | UniformRecurrentPolicy
            Recurrent policy sampling one design per step.
        dynamics: BeliefDynamics
            Belief-conditioned transition.
        reward_fn: BAMDPReward
            Per-step reward.
        alpha: float
            Information-objective robustness parameter threaded into ``dynamics`` and
            ``reward_fn``.
        slew_rate: float
            Penalty on squared changes between consecutive designs. The
            initial previous design is zero.
        num_time_steps: int
            Episode horizon ``T``.
        num_sim_envs: int
            Parallel envs ``N``.
        stochastic: bool
            If ``True``, sample from the policy; otherwise use the mean.

    Returns:
        Rollout
            Batch-major episodes; ``beliefs`` carries the prior belief at
            entry ``0`` followed by the ``T`` post-update beliefs.
    """

    def loop_fn(carry, args):
        cache, belief, policy_carry = carry
        key, time_index = args
        policy_key, dynamics_key, belief_key = random.split(key, 3)

        observation = cache.observations[:, time_index]
        # At time_index = 0 this wraps to the cache's still-zero last design.
        prev_design = cache.designs[:, time_index - 1]
        next_carry, design_sample, design_mean = policy.sample(
            rng_key=policy_key,
            carry=policy_carry,
            observation=observation,
            design=prev_design,
        )
        design = jnp.where(stochastic, design_sample, design_mean)

        next_observation = dynamics.sample(
            rng_key=random.split(dynamics_key, num_sim_envs),
            alpha=alpha,
            belief=belief,
            observation=observation,
            design=design,
        )
        reward = reward_fn(alpha, next_observation, belief, observation, design)
        reward -= slew_rate * jnp.sum(jnp.square(design - prev_design), axis=-1)

        cache = cache._replace(
            observations=cache.observations.at[:, time_index + 1].set(next_observation),
            designs=cache.designs.at[:, time_index].set(design),
        )
        next_belief, _ = dynamics.update_belief(
            rng_key=random.split(belief_key, num_sim_envs),
            alpha=alpha,
            belief=belief,
            observations=cache.observations,
            designs=cache.designs,
            time_index=time_index + 1,
        )
        return (cache, next_belief, next_carry), (reward, next_belief)

    rng_key, belief_key, obs_key, scan_key = random.split(rng_key, 4)

    init_belief = jax.vmap(lambda key: dynamics.init_belief(key, alpha=alpha))(random.split(belief_key, num_sim_envs))
    init_obs = jax.vmap(dynamics.likelihood.init)(random.split(obs_key, num_sim_envs))
    init_carry = policy.reset(num_sim_envs)

    init_cache = Cache(
        observations=tree_buffer(init_obs, num_time_steps + 1),
        designs=jnp.zeros((num_sim_envs, num_time_steps, dynamics.design_dim)),
    )

    (cache, _, _), (rewards, beliefs) = jax.lax.scan(
        f=loop_fn,
        init=(init_cache, init_belief, init_carry),
        xs=(
            random.split(scan_key, num_time_steps),
            jnp.arange(num_time_steps, dtype=jnp.int32),
        ),
    )

    beliefs = jax.tree.map(lambda leaf: jnp.swapaxes(leaf, 0, 1), prepend_tree(init_belief, beliefs))
    return Rollout(
        observations=cache.observations,
        designs=cache.designs,
        rewards=jnp.swapaxes(rewards, 0, 1),
        beliefs=beliefs,
    )


def execute_policy(
    rng_key: Array,
    policy: GaussRecurrentPolicy,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    *,
    alpha: float,
    slew_rate: float = 0.0,
    num_time_steps: int,
    num_sim_envs: int,
    stochastic: bool = True,
) -> dict:
    """Eval-only rollout in the dict layout shared by both variants.

    Args:
        rng_key: Array
            Random key.
        policy: GaussRecurrentPolicy
            Recurrent Gaussian policy sampling one design per step.
        dynamics: BeliefDynamics
            Belief-conditioned transition.
        reward_fn: BAMDPReward
            Per-step reward.
        alpha: float
            Information-objective robustness parameter.
        slew_rate: float
            Penalty on squared changes between consecutive designs. The
            initial previous design is zero.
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
    rollout = collect_rollout(
        rng_key=rng_key,
        policy=policy,
        dynamics=dynamics,
        reward_fn=reward_fn,
        alpha=alpha,
        slew_rate=slew_rate,
        num_time_steps=num_time_steps,
        num_sim_envs=num_sim_envs,
        stochastic=stochastic,
    )
    return {
        "observations": rollout.observations,
        "designs": rollout.designs,
        "rewards": rollout.rewards,
    }


def bellman_targets(
    rng_key: Array,
    policy: GaussRecurrentPolicy,
    targets: RecurrentCriticEnsemble,
    batch: WindowBatch,
    *,
    risk_param: float,
    discount: float,
    entropy_value: Array,
    num_design_samples: int,
) -> Array:
    """Raw risk-sensitive TD values, per transition.

    Args:
        rng_key: Array
            Random key for sampling next designs.
        policy: GaussRecurrentPolicy
            Current online policy. Used to sample next-state designs.
        targets: RecurrentCriticEnsemble
            Target critic ensemble providing the bootstrap Q-values.
        batch: WindowBatch
            Sampled episode windows supplying the time-major observation /
            design windows, rewards, and continuation flags.
        risk_param: float
            Risk parameter.
        discount: float
            Reward discount.
        entropy_value: Array
            SAC entropy coefficient (scalar).
        num_design_samples: int
            Number of design samples per state for the risk-sensitive
            soft value estimate (M).

    Returns:
        Array
            Raw TD values, shape ``(W + L, N)``.
    """
    observations = batch.observations
    designs = batch.designs
    next_policy_hidden = policy.encode_pathwise(observations, designs)[1:]
    next_target_hidden = targets.encode_pathwise(observations, designs)[1:]

    next_design_dist, _ = policy.head.dist(next_policy_hidden)
    sampled_next_designs, sampled_next_log_probs = next_design_dist.sample_and_log_prob(
        seed=rng_key,
        sample_shape=(num_design_samples,),
    )

    q_values = targets.evaluate_batched(next_target_hidden, sampled_next_designs)
    q_min = jnp.min(q_values, axis=0)

    soft_q = q_min - entropy_value * sampled_next_log_probs
    next_value = soft_value(soft_q, risk_param)

    continuation = discount * batch.continuation
    next_value = jnp.where(continuation != 0.0, next_value, 0.0)
    td_values = batch.reward + continuation * next_value
    return td_values


def critic_loss(
    critics: RecurrentCriticEnsemble,
    values: Array,
    batch: WindowBatch,
    *,
    risk_param: float,
) -> tuple[Array, Array]:
    """MSE in ``T_eta``-space between per-head Q and raw TD values.

    Args:
        critics: RecurrentCriticEnsemble
            Online critic ensemble.
        values: Array
            Pre-computed raw TD values, shape ``(W + L, N)``.
        batch: WindowBatch
            Sampled episode windows supplying the time-major observation /
            design windows, the design taken at each step, and the burn-in
            loss mask.
        risk_param: float
            Risk parameter.

    Returns:
        tuple[Array, Array]
            ``(loss, stop_gradient(hidden))``. These features describe the critic
            before its optimizer update; re-encode after changing its parameters.
    """
    designs = batch.designs
    hidden = critics.encode_pathwise(batch.observations, designs)[:-1]
    q_values = critics.evaluate(hidden, designs[1:])
    loss = exponential_mse(q_values, values[None], risk_param, mask=batch.loss_mask)
    return loss, jax.lax.stop_gradient(hidden)


def policy_loss(
    rng_key: Array,
    policy: GaussRecurrentPolicy,
    critics: RecurrentCriticEnsemble,
    critic_hidden: Array,
    batch: WindowBatch,
    *,
    risk_param: float,
    entropy_value: Array,
    num_design_samples: int,
) -> tuple[Array, Array]:
    """Risk-sensitive SAC policy loss, evaluated at fresh policy samples.

    Args:
        rng_key: Array
            Random key for design sampling.
        policy: GaussRecurrentPolicy
            Online policy whose parameters receive the gradient.
        critics: RecurrentCriticEnsemble
            Online critic ensemble (post-update; held constant via
            ``argnums=0`` in the calling ``value_and_grad``).
        critic_hidden: Array
            Stop-gradient critic features recomputed after the critic update.
        batch: WindowBatch
            Sampled episode windows supplying the time-major observation /
            design windows and the burn-in loss mask.
        risk_param: float
            Risk parameter.
        entropy_value: Array
            SAC entropy coefficient (scalar).
        num_design_samples: int
            Number of design samples per state (M).

    Returns:
        tuple[Array, Array]
            ``(loss, log_prob_mean)`` — scalar policy loss and the masked
            mean log-probability of the sampled designs, used by the
            entropy update.
    """
    policy_hidden = policy.encode_pathwise(batch.observations, batch.designs)[:-1]
    design_dist, _ = policy.head.dist(policy_hidden)
    sampled_designs, sampled_log_probs = design_dist.sample_and_log_prob(
        seed=rng_key,
        sample_shape=(num_design_samples,),
    )

    q_values = critics.evaluate_batched(critic_hidden, sampled_designs)
    q_min = jnp.min(q_values, axis=0)

    soft_q = q_min - entropy_value * sampled_log_probs
    loss = -exponential_mean(soft_q, risk_param, mask=batch.loss_mask)
    log_prob_mean = masked_mean(sampled_log_probs, batch.loss_mask)
    return loss, log_prob_mean


@partial(
    nnx.jit,
    static_argnames=(
        "risk_param",
        "discount",
        "num_design_samples",
        "update_policy",
    ),
)
def training_step(
    rng_key: Array,
    batch: WindowBatch,
    policy_state: PolicyState[GaussRecurrentPolicy],
    critic_state: CriticState[RecurrentCriticEnsemble],
    entropy_state: EntropyState,
    *,
    risk_param: float,
    discount: float,
    num_design_samples: int,
    update_policy: bool = True,
) -> dict[str, Array]:
    """Update the critic and target, optionally updating the actor and entropy dual.

    Args:
        rng_key: Array
            Random key for design sampling.
        batch: WindowBatch
            Sampled episode windows.
        policy_state: PolicyState
            Policy learner state, mutated in place.
        critic_state: CriticState
            Critic learner state, mutated in place.
        entropy_state: EntropyState
            Entropy learner state, mutated in place; the dual step is
            skipped when its optimizer is ``None``.
        risk_param: float
            Risk parameter.
        discount: float
            Reward discount.
        num_design_samples: int
            Number of design samples per state (M).
        update_policy: bool
            Whether to step the actor and entropy optimizers. Skipped metrics
            are zero and ``policy/updated`` identifies actual actor steps.

    Returns:
        dict[str, Array]
            Scalar metrics keyed by learner section.
    """
    target_key, policy_key = random.split(rng_key)
    entropy_value = entropy_state.module.value

    values = bellman_targets(
        rng_key=target_key,
        policy=policy_state.module,
        targets=critic_state.target,
        batch=batch,
        risk_param=risk_param,
        discount=discount,
        entropy_value=entropy_value,
        num_design_samples=num_design_samples,
    )

    def _critic_loss(critics):
        return critic_loss(critics, values, batch, risk_param=risk_param)

    (critic_loss_value, _), grads = nnx.value_and_grad(_critic_loss, has_aux=True)(critic_state.module)
    critic_state.optimizer.update(critic_state.module, grads)

    metrics = {
        "critic/loss": critic_loss_value,
        "policy/updated": jnp.asarray(update_policy),
        "policy/loss": jnp.zeros_like(critic_loss_value),
        "policy/log_prob": jnp.zeros_like(critic_loss_value),
        "policy/action_entropy": jnp.zeros_like(critic_loss_value),
        "entropy/value": entropy_value,
        "entropy/target": entropy_state.target,
    }
    if entropy_state.optimizer is not None:
        metrics["entropy/loss"] = jnp.zeros_like(critic_loss_value)

    if update_policy:
        # The encoder was updated with the critic heads; use the same parameter
        # version for both parts of the critic during policy improvement.
        critic_hidden = jax.lax.stop_gradient(
            critic_state.module.encode_pathwise(batch.observations, batch.designs)[:-1]
        )

        def _policy_loss(policy, critics):
            return policy_loss(
                rng_key=policy_key,
                policy=policy,
                critics=critics,
                critic_hidden=critic_hidden,
                batch=batch,
                risk_param=risk_param,
                entropy_value=entropy_value,
                num_design_samples=num_design_samples,
            )

        (policy_loss_value, log_prob), grads = nnx.value_and_grad(_policy_loss, argnums=0, has_aux=True)(
            policy_state.module, critic_state.module
        )
        policy_state.optimizer.update(policy_state.module, grads)

        metrics.update(
            {
                "policy/loss": policy_loss_value,
                "policy/log_prob": log_prob,
                "policy/action_entropy": -log_prob,
            }
        )

        if entropy_state.optimizer is not None:

            def _entropy_loss(module):
                return entropy_loss(module, entropy_state.target, log_prob)

            entropy_loss_value, grads = nnx.value_and_grad(_entropy_loss)(entropy_state.module)
            entropy_state.optimizer.update(entropy_state.module, grads)
            metrics["entropy/loss"] = entropy_loss_value

    update_target(critic_state.target, critic_state.module, critic_state.polyak_step)
    return metrics


def train_actor_critic(
    rng_key: Array,
    policy: GaussRecurrentPolicy,
    critics: RecurrentCriticEnsemble,
    targets: RecurrentCriticEnsemble,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    *,
    alpha: float,
    discount: float = 0.99,
    slew_rate: float = 0.0,
    entropy_init_mult: float = 1.0,
    num_time_steps: int,
    num_sim_envs: int,
    max_buffer_size: int,
    min_buffer_size: int,
    window_length: int = 0,
    burn_in_length: int = 0,
    num_learning_epochs: int,
    num_shared_updates: int,
    shared_batch_size: int,
    num_design_samples: int,
    policy_learning_rate: float = 3e-4,
    num_critic_warmup_epochs: int = 0,
    policy_update_interval: int = 1,
    critic_learning_rate: float = 3e-4,
    polyak_learning_rate: float = 0.005,
    entropy_learning_rate: float | None = 3e-4,
    entropy_decay_rate: float = 0.0,
    entropy_schedule: EntropySchedule | None = None,
    max_gradient_norm: float | None = None,
    proposal_learning_rate: float = 3e-4,
    proposal_batch_size: int | None = None,
    evaluation_callback: Callable | None = None,
    metrics_callback: Callable[[int, dict[str, Array]], None] | None = None,
) -> GaussRecurrentPolicy:
    """Risk-sensitive SAC training loop on the BA-MDP, recurrent variant.

    See ``robayesed.bamdp.actor_critic`` for the argument reference.

    Returns:
        GaussRecurrentPolicy
            The trained online policy.
    """
    validate_update_schedule(num_learning_epochs, num_critic_warmup_epochs, policy_update_interval)
    risk_param = (alpha - 1.0) / alpha

    policy_state = init_policy_state(
        policy=policy,
        learning_rate=policy_learning_rate,
        max_gradient_norm=max_gradient_norm,
    )
    critic_state = init_critic_state(
        critics=critics,
        targets=targets,
        learning_rate=critic_learning_rate,
        polyak_step=polyak_learning_rate,
        max_gradient_norm=max_gradient_norm,
    )
    entropy_state = init_entropy_state(
        init_value=entropy_init_mult,
        design_dim=dynamics.design_dim,
        learning_rate=entropy_learning_rate,
        max_gradient_norm=max_gradient_norm,
        entropy_schedule=entropy_schedule,
        entropy_decay_rate=entropy_decay_rate,
    )
    proposal_state = init_proposal_state(
        dynamics=dynamics,
        learning_rate=proposal_learning_rate,
        max_gradient_norm=max_gradient_norm,
    )
    proposal_batch = proposal_batch_size if proposal_batch_size is not None else shared_batch_size

    buffer = ReplayBuffer(
        obs_dim=dynamics.obs_dim,
        design_dim=dynamics.design_dim,
        capacity=max_buffer_size,
        num_time_steps=num_time_steps,
        window_length=window_length,
        burn_in_length=burn_in_length,
    )
    buffer_state = buffer.init()

    def collect(key, rollout_policy):
        return collect_rollout(
            rng_key=key,
            policy=rollout_policy,
            dynamics=dynamics,
            reward_fn=reward_fn,
            alpha=alpha,
            slew_rate=slew_rate,
            num_time_steps=num_time_steps,
            num_sim_envs=num_sim_envs,
        )

    warmup_policy = make_warmup_policy(policy, dynamics.design_dim)

    while not bool(buffer.ready(buffer_state, min_buffer_size)):
        rng_key, rollout_key = random.split(rng_key)
        rollout = collect(rollout_key, warmup_policy)
        buffer_state = buffer.insert(buffer_state, rollout)

        if proposal_state is not None:
            rng_key, proposal_key = random.split(rng_key)
            update_proposal(
                rng_key=proposal_key,
                proposal_state=proposal_state,
                rollout=rollout,
                batch_size=proposal_batch,
            )

    for epoch in range(num_learning_epochs):
        if entropy_schedule is not None:
            entropy_state.module.log_value[...] = jnp.log(entropy_schedule_value(entropy_schedule, epoch))
        if evaluation_callback is not None:
            evaluation_callback(epoch)

        rng_key, rollout_key = random.split(rng_key)
        rollout = collect(rollout_key, policy)
        buffer_state = buffer.insert(buffer_state, rollout)

        if proposal_state is not None:
            rng_key, proposal_key = random.split(rng_key)
            update_proposal(
                rng_key=proposal_key,
                proposal_state=proposal_state,
                rollout=rollout,
                batch_size=proposal_batch,
            )

        epoch_metrics = []
        for update in range(num_shared_updates):
            actor_step = (epoch - num_critic_warmup_epochs) * num_shared_updates + update + 1
            update_policy = epoch >= num_critic_warmup_epochs and actor_step % policy_update_interval == 0
            rng_key, sample_key, step_key = random.split(rng_key, 3)
            batch = buffer.sample_windows(buffer_state, sample_key, shared_batch_size)
            metrics = training_step(
                rng_key=step_key,
                batch=batch,
                policy_state=policy_state,
                critic_state=critic_state,
                entropy_state=entropy_state,
                discount=discount,
                risk_param=risk_param,
                num_design_samples=num_design_samples,
                update_policy=update_policy,
            )
            if metrics_callback is not None:
                epoch_metrics.append(metrics)

        if metrics_callback is not None:
            metrics_callback(
                epoch + 1, jax.tree.map(lambda *xs: jnp.stack(xs), *epoch_metrics) if epoch_metrics else {}
            )

        if entropy_state.optimizer is not None and epoch >= num_critic_warmup_epochs:
            entropy_state = entropy_state._replace(target=entropy_state.target - entropy_decay_rate)

    if evaluation_callback is not None:
        evaluation_callback(num_learning_epochs)

    return policy
