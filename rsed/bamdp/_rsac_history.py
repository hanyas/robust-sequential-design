"""
Risk-sensitive soft policy-critic on the BA-MDP, recurrent-history variant.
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

from rsed.buffer import HistoryBatch
from rsed.buffer import HistoryBuffer
from rsed.critic import RecurrentHistoryCriticEnsemble
from rsed.inference import Cache
from rsed.policy import EntropyMult
from rsed.policy import RecurrentHistoryGaussPolicy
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


def masked_mean(x: Array, mask: Array) -> Array:
    """Masked mean with broadcasting over leading axes.

    Args:
        x: Array
            Values to average. May carry additional leading axes beyond
            ``mask``.
        mask: Array
            Binary mask of shape ``(T, N)``. ``1.0`` on training positions,
            ``0.0`` on burn-in.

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


def step_policy(
    rng_key: PRNGKey,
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
        rng_key: PRNGKey
            Random key.
        cache: Cache
            Trajectory caches at the start of the step.
        belief: Belief
            Per-env belief at the start of the step.
        policy_carry: list[Array]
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
    rng_key: PRNGKey,
    alpha: float,
    policy: RecurrentHistoryGaussPolicy,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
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
        rng_key: PRNGKey
            Random key.
        policy: RecurrentHistoryGaussPolicy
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

    Returns:
        dict
            ``observations`` of shape ``(N, T+1, obs_dim)``,
            ``designs`` of shape ``(N, T+1, design_dim)``, and
            ``rewards`` of shape ``(N, T)``.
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

    init_design = jnp.zeros((num_sim_envs, 1, dynamics.design_dim))
    designs = jnp.concatenate([init_design, cache.designs], axis=1)
    return {
        "observations": cache.observations,
        "designs": designs,
        "rewards": jnp.swapaxes(all_rewards, 0, 1),
    }


@partial(
    nnx.jit,
    static_argnames=("discount", "num_design_samples", "risk_param"),
)
def evaluate_target(
    rng_key: PRNGKey,
    batch: HistoryBatch,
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
        rng_key: PRNGKey
            Random key for sampling next designs.
        batch: HistoryBatch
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
    batch: HistoryBatch,
    critics: RecurrentHistoryCriticEnsemble,
    risk_param: float,
) -> tuple[Array, Array]:
    """MSE in ``T_eta``-space between per-head Q and shared values.

    Args:
        values: Array
            Pre-computed TD values in ``T_eta``-space, shape ``(T, N)``.
        batch: HistoryBatch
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
    rng_key: PRNGKey,
    batch: HistoryBatch,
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
        rng_key: PRNGKey
            Random key for design sampling.
        batch: HistoryBatch
            Sampled window.
        policy: RecurrentHistoryGaussPolicy
            Online policy whose parameters receive the gradient.
        critics: RecurrentHistoryCriticEnsemble
            Online critic ensemble (post-update; treated as constant
            w.r.t. its own params via ``argnums=0`` in the calling
            ``value_and_grad``).
        hidden: Array
            Stop-gradient'd critic hidden states from the preceding
            ``critic_loss`` forward, shape ``(T, N, hidden_dim)``.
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
    batch: HistoryBatch,
    critics: RecurrentHistoryCriticEnsemble,
    critic_opt: nnx.Optimizer,
    *,
    risk_param: float,
) -> tuple[Array, Array]:
    """One critic gradient step.

    Takes pre-computed ``values`` (produced by a separately-jit'd
    ``evaluate_target`` call) and runs a single Adam step on ``critics``.
    Returns the loss alongside the stop-gradient'd critic hidden states
    from this forward pass, reusable by the policy update.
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
    rng_key: PRNGKey,
    batch: HistoryBatch,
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
    targets: RecurrentHistoryCriticEnsemble,
    critics: RecurrentHistoryCriticEnsemble,
    polyak_lr: float,
) -> None:
    """In-place Polyak averaging of the target critic.

    Args:
        targets: RecurrentHistoryCriticEnsemble
            Target ensemble, mutated in place.
        critics: RecurrentHistoryCriticEnsemble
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
    policy: RecurrentHistoryGaussPolicy,
    critics: RecurrentHistoryCriticEnsemble,
    targets: RecurrentHistoryCriticEnsemble,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    *,
    num_epochs: int,
    num_sim_envs: int,
    num_time_steps: int,
    num_design_samples: int,
    max_buffer_size: int,
    min_buffer_size: int,
    batch_size: int,
    num_updates: int,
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
      ``num_steps_per_epoch`` SAC updates (target eval -> critic step ->
      policy step -> entropy step -> polyak step) on freshly sampled
      windows.

    Policy and critics must be pre-constructed by the caller; ``targets``
    should be an independent copy of ``critics`` (e.g.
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
        policy: RecurrentHistoryGaussPolicy
            Recurrent Gaussian policy, mutated in place.
        critics: RecurrentHistoryCriticEnsemble
            Online critic ensemble, mutated in place.
        targets: RecurrentHistoryCriticEnsemble
            Target critic ensemble, Polyak-averaged from ``critics``.
        alpha: float
            Sibson robustness parameter in ``(0, 1]``. Internally
            converted to ``risk_param = (alpha - 1) / alpha``.
        num_epochs: int
            Number of training epochs.
        num_sim_envs: int
            Parallel envs ``N`` rolled out per epoch.
        num_updates: int
            Total number of gradient updates to perform.
        num_design_samples: int
            Designs drawn per state in the V-estimate and policy loss
            (M).
        max_buffer_size: int
            Replay-buffer capacity in episodes.
        min_buffer_size: int
            Buffer size at which the warm-up phase ends and per-epoch
            gradient updates begin.
        batch_size: int
            Windows per gradient step.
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
            Initial value of the SAC entropy multiplier (held in an
            ``EntropyMult`` module). With ``entropy_lr=None`` this is
            also the fixed value used throughout training.
        entropy_decay: float
            Per-epoch decrement applied to ``entropy_target``. Only takes
            effect when ``entropy_lr`` is set.
        window_length: int
            ``L``, size of the loss-contributing tail of each sample.
            Pass ``0`` or ``num_time_steps`` for full-episode training.
        burn_in_length: int
            ``W``, size of the encoder warm-up prefix (R2D2-style).
        callback: Callable | None
            ``fn(epoch)`` called at the start of every training epoch and
            once more after the final epoch.

    Returns:
        RecurrentHistoryGaussPolicy
            The trained online policy.
    """
    risk_param = (alpha - 1.0) / alpha

    policy_opt = nnx.Optimizer(policy, optax.adam(policy_lr), wrt=nnx.Param)
    critic_opt = nnx.Optimizer(critics, optax.adam(critic_lr), wrt=nnx.Param)

    obs_dim = dynamics.obs_dim
    design_dim = dynamics.design_dim

    entropy_mult = EntropyMult(init_value=entropy_mult)
    entropy_target = jnp.asarray(-design_dim, jnp.float32)
    entropy_opt = nnx.Optimizer(entropy_mult, optax.adam(entropy_lr), wrt=nnx.Param) if entropy_lr != 0.0 else None

    buffer = HistoryBuffer(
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

        for _ in range(num_updates):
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
