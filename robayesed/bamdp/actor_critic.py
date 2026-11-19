"""Public entry points for risk-sensitive soft actor-critic on the BA-MDP."""

from __future__ import annotations

from typing import Callable

from jax import Array

from robayesed.bamdp import _rsac_pooling
from robayesed.bamdp import _rsac_recurrent
from robayesed.bamdp.schedules import EntropySchedule
from robayesed.critic.pooling import PoolingCriticEnsemble
from robayesed.critic.recurrent import RecurrentCriticEnsemble
from robayesed.policy.pooling import GaussPoolingPolicy
from robayesed.policy.recurrent import GaussRecurrentPolicy
from robayesed.types import BAMDPReward
from robayesed.types import BeliefDynamics


def actor_critic(
    rng_key: Array,
    policy: GaussPoolingPolicy | GaussRecurrentPolicy,
    critics: PoolingCriticEnsemble | RecurrentCriticEnsemble,
    targets: PoolingCriticEnsemble | RecurrentCriticEnsemble,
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
) -> GaussPoolingPolicy | GaussRecurrentPolicy:
    """Train a BA-MDP risk-sensitive SAC policy.

    Args:
        rng_key: Array
            Random key.
        policy: Policy
            Online policy, mutated in place. Its concrete type
            (``GaussPoolingPolicy`` / ``GaussRecurrentPolicy``) selects
            the variant.
        critics: Critic
            Online critic ensemble, mutated in place. Must be the
            ensemble matching the policy's variant.
        targets: Critic
            Target critic ensemble of the same concrete type as
            ``critics``, Polyak-averaged from it (e.g.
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
            Initial value of the SAC entropy multiplier. With
            ``entropy_learning_rate=None`` this is also the fixed value used
            throughout training unless ``entropy_schedule`` is provided.
        num_time_steps: int
            Episode horizon ``T``.
        num_sim_envs: int
            Parallel envs ``N`` rolled out per epoch.
        max_buffer_size: int
            Replay-buffer capacity in episodes.
        min_buffer_size: int
            Buffer fill in episodes at which the warm-up phase ends and
            gradient updates begin. Warm-up always uses a uniform policy on
            ``[-1, 1]^design_dim``, constructed by ``make_warmup_policy``.
        window_length: int
            ``L``, size of the loss-contributing tail of each sampled
            window. Recurrent variant only; pass ``0`` (or ``T``) for
            full-episode training.
        burn_in_length: int
            ``W``, size of the encoder warm-up prefix (R2D2-style).
            Recurrent variant only.
        num_learning_epochs: int
            Number of training epochs.
        num_shared_updates: int
            Gradient updates per epoch; each update draws one shared
            batch for the critic, policy, and entropy steps.
        shared_batch_size: int
            Samples per shared gradient step: episode windows for the
            recurrent variant, flat transitions for the pooled variant.
        num_design_samples: int
            Designs drawn per state in the V-estimate and policy loss
            (M).
        policy_learning_rate: float
            Adam learning rate for the policy.
        num_critic_warmup_epochs: int
            Initial learning epochs that collect policy rollouts and fit only
            the critics and targets. Actor and entropy optimizers remain fixed.
        policy_update_interval: int
            Critic updates per actor and entropy update, after critic warm-up.
            The counter continues across epoch boundaries.
        critic_learning_rate: float
            Adam learning rate for the critic ensemble.
        polyak_learning_rate: float
            Target-network soft-update step.
        entropy_learning_rate: float | None
            Adam learning rate for the SAC v2 dual update on
            ``log entropy_init_mult``. ``None`` keeps the multiplier fixed at
            ``entropy_init_mult`` unless ``entropy_schedule`` is provided.
        entropy_decay_rate: float
            Per-epoch decrement applied to ``entropy_target``. Only takes
            effect when ``entropy_learning_rate`` is set, after critic warm-up.
        entropy_schedule: EntropySchedule | None
            Optional callable from zero-based learning epoch to a finite,
            positive scalar multiplier. Evaluated before each epoch's updates;
            its epoch-zero value overrides ``entropy_init_mult``. Requires
            ``entropy_learning_rate=None`` and ``entropy_decay_rate=0``.
            The actor and critic targets use the same scheduled coefficient.
        max_gradient_norm: float | None
            If set, clip the global gradient norm to this value before every
            Adam step, applied identically to the policy, critic, entropy,
            and proposal optimizers. ``None`` disables clipping.
        proposal_learning_rate: float
            Adam learning rate for the belief kernel's proposal M-step. Only
            takes effect when ``dynamics.kernel`` is a ``TrainableKernel``
            (a learned RWMH / IMH proposal); fixed kernels ignore it. The
            proposal is fitted each epoch to the rollout's (belief, history)
            pairs, the RSAC analogue of the SMC score-climbing M-step.
        proposal_batch_size: int | None
            Mini-batch size for the proposal M-step; defaults to
            ``shared_batch_size`` when ``None``.
        evaluation_callback: Callable | None
            ``fn(epoch)`` called at the start of every training epoch and
            once more after the final epoch.
        metrics_callback: Callable | None
            Optional ``fn(completed_epoch, metrics)`` called after each
            epoch's gradient updates. Epochs are numbered from one; each
            metric is an array with one entry per shared update. Receives
            an empty dict when there are no updates. ``entropy/value`` is
            the applied multiplier; ``policy/action_entropy`` is the sampled
            conditional action entropy on replay histories. Actor and entropy
            loss metrics are zero on critic-only steps; use ``policy/updated``
            to select actual actor updates when summarizing them. The existing
            ``evaluation_callback(epoch)`` interface and timing are unchanged.

    Returns:
        Policy
            The trained online policy (same concrete type as the input
            ``policy``).
    """
    if isinstance(policy, GaussPoolingPolicy):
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
            window_length=window_length,
            burn_in_length=burn_in_length,
            num_learning_epochs=num_learning_epochs,
            num_shared_updates=num_shared_updates,
            shared_batch_size=shared_batch_size,
            num_design_samples=num_design_samples,
            policy_learning_rate=policy_learning_rate,
            num_critic_warmup_epochs=num_critic_warmup_epochs,
            policy_update_interval=policy_update_interval,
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

    if not isinstance(critics, RecurrentCriticEnsemble):
        raise TypeError(f"GaussRecurrentPolicy requires a RecurrentCriticEnsemble; got {type(critics).__name__}.")
    if not isinstance(targets, RecurrentCriticEnsemble):
        raise TypeError(f"GaussRecurrentPolicy requires recurrent target critics; got {type(targets).__name__}.")
    return _rsac_recurrent.train_actor_critic(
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
        window_length=window_length,
        burn_in_length=burn_in_length,
        num_learning_epochs=num_learning_epochs,
        num_shared_updates=num_shared_updates,
        shared_batch_size=shared_batch_size,
        num_design_samples=num_design_samples,
        policy_learning_rate=policy_learning_rate,
        num_critic_warmup_epochs=num_critic_warmup_epochs,
        policy_update_interval=policy_update_interval,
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
    policy: GaussPoolingPolicy | GaussRecurrentPolicy,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    *,
    alpha: float,
    slew_rate: float = 0.0,
    num_time_steps: int,
    num_sim_envs: int,
    stochastic: bool = True,
) -> dict:
    """Eval-only rollout, dispatched on the policy type.

    Args:
        rng_key: Array
            Random key.
        policy: Policy
            Policy used to sample designs; its concrete type selects the
            variant.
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
    if isinstance(policy, GaussPoolingPolicy):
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
    return _rsac_recurrent.execute_policy(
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
