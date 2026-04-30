"""
Risk-sensitive soft policy-critic on the BA-MDP, set-encoder variant.
"""

from __future__ import annotations

from functools import partial
from typing import Callable, NamedTuple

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
from rsed.critic import PooledCriticEnsemble
from rsed.policy import EntropyMult
from rsed.policy import PooledGaussPolicy
from rsed.types import BAMDPReward
from rsed.types import BeliefDynamics
from rsed.types import PRNGKey
from rsed.types import SMCBelief


class Rollout(NamedTuple):
    """Per-env rollout carry between successive ``step_rollout`` calls.

    Fields:
        observations: Array
            Observation trajectory, shape ``(num_sim_envs, T + 1, obs_dim)``.
            At the start of decision time ``t``, ``observations[:, t]``
            is the current observation.
        designs: Array
            Design trajectory, shape ``(num_sim_envs, T, design_dim)``.
        belief: SMCBelief
            Per-env SMC belief at the current decision time. Each leaf has
            leading shape ``(num_sim_envs, ...)``.
    """

    designs: Array
    belief: SMCBelief
    observations: Array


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
    policy: PooledGaussPolicy,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    num_sim_envs: int,
    num_time_steps: int,
    stochastic: bool = True,
) -> tuple[Rollout, PooledBatch]:
    """Roll ``num_sim_envs`` parallel envs out for ``num_time_steps`` decisions.

    Mirrors the structure of ``rsed.bamdp.rsac.execute_policy``: a single
    ``jax.lax.scan`` over the horizon, with ``policy``, ``dynamics``, and
    ``reward_fn`` closed over.

    Returns:
        tuple[Rollout, PooledBatch]
            ``final_state``: the rollout carry after the last step
            (``observations``, ``designs``, ``belief``). ``transitions``:
            stacked per-step transitions with leading shape
            ``(num_time_steps, num_sim_envs, ...)``.
    """

    def step_fn(state, inputs):
        step_key, t = inputs
        policy_key, dynamics_key, belief_key = random.split(step_key, 3)

        curr_mask = jnp.arange(num_time_steps) < t
        next_mask = jnp.arange(num_time_steps) < (t + 1)

        mask_size = (num_sim_envs, num_time_steps)
        curr_mask = jnp.broadcast_to(curr_mask, mask_size).astype(jnp.float32)
        next_mask = jnp.broadcast_to(next_mask, mask_size).astype(jnp.float32)

        _, design_sample, design_mean = policy.sample(
            rng_key=policy_key,
            observations=state.observations,
            designs=state.designs,
            mask=curr_mask,
        )
        design = jnp.where(stochastic, design_sample, design_mean)

        curr_obs = state.observations[:, t]
        dyn_keys = random.split(dynamics_key, num_sim_envs)
        next_obs = dynamics.sample(
            rng_key=dyn_keys,
            alpha=alpha,
            belief=state.belief,
            observation=curr_obs,
            design=design,
        )
        reward = reward_fn(
            alpha=alpha,
            next_observation=next_obs,
            belief=state.belief,
            observation=curr_obs,
            design=design,
        )

        new_observations = state.observations.at[:, t + 1].set(next_obs)
        new_designs = state.designs.at[:, t].set(design)

        belief_keys = random.split(belief_key, num_sim_envs)
        next_belief = dynamics.update_belief(
            rng_key=belief_keys,
            alpha=alpha,
            belief=state.belief,
            observations=new_observations,
            designs=new_designs,
            time_index=t + 1,
        )

        next_state = Rollout(
            observations=new_observations,
            designs=new_designs,
            belief=next_belief,
        )
        terminal = (t + 1 == num_time_steps).astype(jnp.float32)
        transition = PooledBatch(
            observations=new_observations,
            designs=new_designs,
            mask=curr_mask,
            next_mask=next_mask,
            reward=reward,
            terminal=jnp.broadcast_to(terminal, (num_sim_envs,)),
        )
        return next_state, transition

    design_dim = dynamics.design_dim
    obs_dim = dynamics.obs_dim

    rng_key, belief_init_key, init_subkey, scan_key = random.split(rng_key, 4)
    init_keys = random.split(init_subkey, num_sim_envs)
    init_obs = jax.vmap(dynamics.likelihood.init)(init_keys)

    designs = jnp.zeros((num_sim_envs, num_time_steps, design_dim))
    observations = jnp.zeros((num_sim_envs, num_time_steps + 1, obs_dim))
    observations = observations.at[:, 0].set(init_obs)

    belief_keys = random.split(belief_init_key, num_sim_envs)
    belief = jax.vmap(dynamics.init_belief)(belief_keys)

    init_state = Rollout(observations=observations, designs=designs, belief=belief)

    rollout, transitions = jax.lax.scan(
        f=step_fn,
        init=init_state,
        xs=(
            random.split(scan_key, num_time_steps),
            jnp.arange(num_time_steps, dtype=jnp.int32),
        ),
    )

    return rollout, transitions


def execute_policy(
    rng_key: PRNGKey,
    policy: PooledGaussPolicy,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    alpha: float,
    num_time_steps: int,
    num_episodes: int,
    *,
    stochastic: bool = True,
) -> dict:
    """Eval-only rollout, dict layout for symmetry with the other variants.

    Thin adapter over ``rollout_policy`` that drops the trajectory caches
    of ``Rollout`` / ``PooledBatch`` and returns just
    ``observations`` / ``designs`` / ``rewards``.

    Note: ``designs`` here has shape ``(N, T, design_dim)`` (the per-step
    designs, no leading zero) — different from the recurrent / belief
    variants which return ``(N, T+1, design_dim)`` (an extra zero design
    prepended at index 0).

    Args:
        rng_key: PRNGKey
            Random key.
        policy: PooledGaussPolicy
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
    rollout, transitions = rollout_policy(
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
        "observations": rollout.observations,
        "designs": rollout.designs,
        "rewards": jnp.swapaxes(transitions.reward, 0, 1),
    }


@partial(
    nnx.jit,
    static_argnames=("risk_param", "discount", "num_design_samples"),
)
def evaluate_targets(
    rng_key: PRNGKey,
    batch: PooledBatch,
    policy: PooledGaussPolicy,
    targets: PooledCriticEnsemble,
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
        policy: PooledGaussPolicy
            Current online policy. Used to sample next-state designs.
        target: PooledCriticEnsemble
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
    critics: PooledCriticEnsemble,
    risk_param: float,
) -> Array:
    """MSE in ``T_eta``-space between per-head Q and shared values.

    Args:
        critics: PooledCriticEnsemble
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
    policy: PooledGaussPolicy,
    critics: PooledCriticEnsemble,
    *,
    risk_param: float,
    entropy_mult: Array,
    num_design_samples: int,
) -> tuple[Array, Array]:
    """Risk-sensitive SAC policy loss, evaluated at fresh policy samples.

    Args:
        rng_key: PRNGKey
            Random key for action sampling.
        policy: PooledGaussPolicy
            Online policy whose parameters receive the gradient.
        critics: PooledCriticEnsemble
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
    critics: PooledCriticEnsemble,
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
    batch: PooledBatch,
    policy: PooledGaussPolicy,
    policy_opt: nnx.Optimizer,
    critics: PooledCriticEnsemble,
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
    targets: PooledCriticEnsemble,
    critics: PooledCriticEnsemble,
    polyak_lr: float,
) -> None:
    """In-place Polyak averaging of the target critic.

    Args:
        targets: PooledCriticEnsemble
            Target ensemble, mutated in place.
        critics: PooledCriticEnsemble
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
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    policy: PooledGaussPolicy,
    critics: PooledCriticEnsemble,
    targets: PooledCriticEnsemble,
    *,
    alpha: float,
    num_epochs: int,
    num_sim_envs: int,
    num_time_steps: int,
    num_design_samples: int,
    num_steps_per_epoch: int = 64,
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
) -> PooledGaussPolicy:
    """Risk-sensitive SAC training loop (set encoder), batched cadence.

    - Warm-up: before the first epoch, run rollouts repeatedly until the
      buffer holds at least ``min_buffer_size`` transitions.
    - Per epoch: collect one rollout of ``num_sim_envs`` parallel envs for
      ``T`` decisions, push the ``num_sim_envs * T`` transitions into the
      buffer, then take ``num_steps_per_epoch`` SAC updates (critic step →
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
        policy: PooledGaussPolicy
            Set-encoder Gaussian policy, mutated in place.
        critics: PooledCriticEnsemble
            Online critic ensemble, mutated in place.
        targets: PooledCriticEnsemble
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
        num_steps_per_epoch: int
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
        PooledGaussPolicy
            The trained policy module.
    """
    risk_param = (alpha - 1.0) / alpha

    policy_opt = nnx.Optimizer(policy, optax.adam(policy_lr), wrt=nnx.Param)
    critic_opt = nnx.Optimizer(critics, optax.adam(critic_lr), wrt=nnx.Param)

    obs_dim = dynamics.obs_dim
    design_dim = dynamics.design_dim

    entropy_mult = EntropyMult(init_value=entropy_mult)
    entropy_target = jnp.asarray(-design_dim, jnp.float32)
    entropy_opt = nnx.Optimizer(entropy_mult, optax.adam(entropy_lr), wrt=nnx.Param) if entropy_lr is not None else None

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

        for _ in range(num_steps_per_epoch):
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
