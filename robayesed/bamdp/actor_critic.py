"""Public entry points for risk-sensitive soft actor-critic on the BA-MDP."""

from __future__ import annotations

from typing import Callable

from jax import Array

from robayesed.bamdp import _rsac_pooling
from robayesed.bamdp.schedules import EntropySchedule
from robayesed.critic.pooling import PoolingCriticEnsemble
from robayesed.policy.pooling import GaussPoolingPolicy
from robayesed.types import BAMDPReward
from robayesed.types import BeliefDynamics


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
    slew_rate: float = 0.0,
    entropy_init_mult: float = 1.0,
    num_time_steps: int,
    num_sim_envs: int,
    max_buffer_size: int,
    min_buffer_size: int,
    num_learning_epochs: int,
    num_shared_updates: int,
    shared_batch_size: int,
    num_design_samples: int,
    policy_learning_rate: float = 3e-4,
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
) -> GaussPoolingPolicy:
    """Train a BA-MDP risk-sensitive SAC policy with pooled-history networks.

    Args:
        rng_key: Array
            Random key.
        policy: GaussPoolingPolicy
            Online policy, mutated in place.
        critics: PoolingCriticEnsemble
            Online critic ensemble, mutated in place.
        targets: PoolingCriticEnsemble
            Target critic ensemble, Polyak-averaged from ``critics`` (e.g.
            ``nnx.clone(critics)``).
        dynamics: BeliefDynamics
            Belief-conditioned transition.
        reward_fn: BAMDPReward
            Per-step reward.
        alpha: float
            Information-objective robustness parameter. Internally converted to
            ``risk_param = (alpha - 1) / alpha``.
        discount: float
            Reward discount factor gamma.
        slew_rate: float
            Penalty on squared changes between consecutive designs. The
            initial previous design is zero.
        entropy_init_mult: float
            Initial SAC entropy multiplier; kept fixed when ``entropy_learning_rate=None`` and no schedule is given.
        num_time_steps: int
            Episode horizon ``T``.
        num_sim_envs: int
            Parallel envs ``N`` rolled out per epoch.
        max_buffer_size: int
            Replay-buffer capacity in episodes.
        min_buffer_size: int
            Episodes collected with a uniform warm-up policy before gradient updates begin.
        num_learning_epochs: int
            Number of training epochs.
        num_shared_updates: int
            Gradient updates per epoch; each update draws one shared
            batch for the critic, policy, and entropy steps.
        shared_batch_size: int
            Flat transitions per shared gradient step.
        num_design_samples: int
            Designs drawn per state in the V-estimate and policy loss
            (M).
        policy_learning_rate: float
            Adam learning rate for the policy.
        critic_learning_rate: float
            Adam learning rate for the critic ensemble.
        polyak_learning_rate: float
            Target-network soft-update step.
        entropy_learning_rate: float | None
            Adam learning rate for the dual update on the log multiplier; ``None`` keeps it fixed.
        entropy_decay_rate: float
            Per-epoch decrement of the entropy target; only used with ``entropy_learning_rate``.
        entropy_schedule: EntropySchedule | None
            Optional map from zero-based learning epoch to a positive multiplier, applied before each epoch.
            Requires ``entropy_learning_rate=None`` and ``entropy_decay_rate=0``.
        max_gradient_norm: float | None
            Global-norm gradient clip shared by all optimizers; ``None`` disables clipping.
        proposal_learning_rate: float
            Adam learning rate for the proposal M-step; used only when ``dynamics.kernel`` is a ``TrainableKernel``.
        proposal_batch_size: int | None
            Mini-batch size for the proposal M-step; defaults to
            ``shared_batch_size`` when ``None``.
        evaluation_callback: Callable | None
            ``fn(epoch)`` called at the start of every training epoch and
            once more after the final epoch.
        metrics_callback: Callable | None
            Optional ``fn(completed_epoch, metrics)`` called after each epoch's updates; epochs count from one
            and each metric holds one entry per shared update.

    Returns:
        GaussPoolingPolicy
            The trained online policy.
    """
    if not isinstance(policy, GaussPoolingPolicy):
        raise TypeError(f"actor_critic requires a GaussPoolingPolicy; got {type(policy).__name__}.")
    if not isinstance(critics, PoolingCriticEnsemble):
        raise TypeError(f"GaussPoolingPolicy requires a PoolingCriticEnsemble; got {type(critics).__name__}.")
    if not isinstance(targets, PoolingCriticEnsemble):
        raise TypeError(f"GaussPoolingPolicy requires pooling target critics; got {type(targets).__name__}.")
    return _rsac_pooling.train_actor_critic(
        rng_key=rng_key,
        policy=policy,
        critics=critics,
        targets=targets,
        dynamics=dynamics,
        reward_fn=reward_fn,
        alpha=alpha,
        discount=discount,
        slew_rate=slew_rate,
        entropy_init_mult=entropy_init_mult,
        num_time_steps=num_time_steps,
        num_sim_envs=num_sim_envs,
        max_buffer_size=max_buffer_size,
        min_buffer_size=min_buffer_size,
        num_learning_epochs=num_learning_epochs,
        num_shared_updates=num_shared_updates,
        shared_batch_size=shared_batch_size,
        num_design_samples=num_design_samples,
        policy_learning_rate=policy_learning_rate,
        critic_learning_rate=critic_learning_rate,
        polyak_learning_rate=polyak_learning_rate,
        entropy_learning_rate=entropy_learning_rate,
        entropy_decay_rate=entropy_decay_rate,
        entropy_schedule=entropy_schedule,
        max_gradient_norm=max_gradient_norm,
        proposal_learning_rate=proposal_learning_rate,
        proposal_batch_size=proposal_batch_size,
        evaluation_callback=evaluation_callback,
        metrics_callback=metrics_callback,
    )


def execute_policy(
    rng_key: Array,
    policy: GaussPoolingPolicy,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    *,
    alpha: float,
    slew_rate: float = 0.0,
    num_time_steps: int,
    num_sim_envs: int,
    stochastic: bool = True,
) -> dict:
    """Eval-only rollout of a pooled-history policy.

    Args:
        rng_key: Array
            Random key.
        policy: GaussPoolingPolicy
            Policy used to sample designs.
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
    return _rsac_pooling.execute_policy(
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
