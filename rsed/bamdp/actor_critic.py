"""
Public entry points for risk-sensitive soft actor-critic on the BA-MDP.

Three interchangeable variants implement the same algorithm and differ
only in how they represent the BA-MDP state:

- belief (``_rsac_belief``): networks condition on the particle belief
  ``(b_t, x_t)`` directly.
- pooled (``_rsac_pooled``): networks condition on a
  permutation-invariant set encoding of the ``(design, observation)``
  history.
- recurrent (``_rsac_recurrent``): networks condition on a GRU encoding
  of the ``(observation, design)`` history.

The variant is selected from the ``(policy, critics)`` types, so
switching representation means swapping the networks — the trainer call
stays the same.
"""

from __future__ import annotations

from typing import Callable

from jax import Array

from rsed.bamdp import _rsac_belief
from rsed.bamdp import _rsac_pooled
from rsed.bamdp import _rsac_recurrent
from rsed.critic import BeliefCriticEnsemble
from rsed.critic import Critic
from rsed.critic import PooledHistoryCriticEnsemble
from rsed.critic import RecurrentHistoryCriticEnsemble
from rsed.policy import BeliefGaussPolicy
from rsed.policy import Policy
from rsed.policy import PooledHistoryGaussPolicy
from rsed.policy import RecurrentHistoryGaussPolicy
from rsed.types import BAMDPReward
from rsed.types import BeliefDynamics


def _route(policy, critics):
    """Pick the implementation module for a given ``(policy, critics)`` pair.

    For ``execute_policy`` callers may pass ``critics=None``: the critic
    type isn't used by the rollout, only the policy type is.

    Args:
        policy:
            Online policy instance; its concrete type selects the variant.
        critics:
            Online critic ensemble, or ``None``; validated against the
            policy's variant when given.

    Returns:
        module
            The implementation module of the selected variant.
    """
    if isinstance(policy, BeliefGaussPolicy):
        if critics is not None and not isinstance(critics, BeliefCriticEnsemble):
            raise TypeError("BeliefGaussPolicy requires a BeliefCriticEnsemble; " f"got {type(critics).__name__}.")
        return _rsac_belief
    if isinstance(policy, PooledHistoryGaussPolicy):
        if critics is not None and not isinstance(critics, PooledHistoryCriticEnsemble):
            raise TypeError(
                "PooledHistoryGaussPolicy requires a PooledHistoryCriticEnsemble; " f"got {type(critics).__name__}."
            )
        return _rsac_pooled
    if isinstance(policy, RecurrentHistoryGaussPolicy):
        if critics is not None and not isinstance(critics, RecurrentHistoryCriticEnsemble):
            raise TypeError(
                "RecurrentHistoryGaussPolicy requires a RecurrentHistoryCriticEnsemble; "
                f"got {type(critics).__name__}."
            )
        return _rsac_recurrent
    raise TypeError(
        f"unsupported policy type {type(policy).__name__}; expected one of "
        "BeliefGaussPolicy, PooledHistoryGaussPolicy, RecurrentHistoryGaussPolicy."
    )


def actor_critic(
    rng_key: Array,
    policy: Policy,
    critics: Critic,
    targets: Critic,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    *,
    alpha: float,
    discount: float = 0.99,
    entropy_mult: float = 1.0,
    num_time_steps: int,
    num_sim_envs: int,
    max_buffer_size: int,
    min_buffer_size: int,
    window_length: int = 0,
    burn_in_length: int = 0,
    num_epochs: int,
    num_updates_per_epoch: int,
    batch_size: int,
    num_design_samples: int,
    policy_lr: float = 3e-4,
    critic_lr: float = 3e-4,
    polyak_lr: float = 0.005,
    entropy_lr: float | None = 3e-4,
    entropy_decay: float = 0.0,
    callback: Callable | None = None,
) -> Policy:
    """Train a BA-MDP risk-sensitive SAC policy.

    All variants share the same loop shape — warm-up until the buffer is
    ready, then per epoch: collect ``num_sim_envs`` parallel episodes of
    ``T`` decisions and take ``num_updates_per_epoch`` SAC updates
    (target eval -> critic step -> policy step -> entropy step -> polyak
    step). The belief variant interleaves the epoch's updates with its
    env steps (classic off-policy SAC cadence) and therefore requires
    ``num_updates_per_epoch`` to be a positive multiple of
    ``num_time_steps``; the other variants run all updates after the
    epoch's rollout.

    Args:
        rng_key: Array
            Random key.
        policy: Policy
            Online policy, mutated in place. Its concrete type
            (``BeliefGaussPolicy`` / ``PooledHistoryGaussPolicy`` /
            ``RecurrentHistoryGaussPolicy``) selects the variant.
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
            Sibson robustness parameter. Internally converted to
            ``risk_param = (alpha - 1) / alpha``.
        discount: float
            Reward discount factor gamma.
        entropy_mult: float
            Initial value of the SAC entropy multiplier. With
            ``entropy_lr=None`` this is also the fixed value used
            throughout training.
        num_time_steps: int
            Episode horizon ``T``.
        num_sim_envs: int
            Parallel envs ``N`` rolled out per epoch.
        max_buffer_size: int
            Replay-buffer capacity in episodes (the flat-transition
            variants allocate ``max_buffer_size * T`` rows).
        min_buffer_size: int
            Buffer fill in episodes at which the warm-up phase ends and
            gradient updates begin.
        window_length: int
            ``L``, size of the loss-contributing tail of each sampled
            window. Recurrent variant only; pass ``0`` (or ``T``) for
            full-episode training.
        burn_in_length: int
            ``W``, size of the encoder warm-up prefix (R2D2-style).
            Recurrent variant only.
        num_epochs: int
            Number of training epochs.
        num_updates_per_epoch: int
            Gradient updates per epoch.
        batch_size: int
            Samples per gradient step: episode windows for the recurrent
            variant, flat transitions for the belief / pooled variants.
        num_design_samples: int
            Designs drawn per state in the V-estimate and policy loss
            (M).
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
        entropy_decay: float
            Per-epoch decrement applied to ``entropy_target``. Only takes
            effect when ``entropy_lr`` is set.
        callback: Callable | None
            ``fn(epoch)`` called at the start of every training epoch and
            once more after the final epoch.

    Returns:
        Policy
            The trained online policy (same concrete type as the input
            ``policy``).
    """
    impl = _route(policy, critics)
    return impl.actor_critic(
        rng_key=rng_key,
        policy=policy,
        critics=critics,
        targets=targets,
        dynamics=dynamics,
        reward_fn=reward_fn,
        alpha=alpha,
        discount=discount,
        entropy_mult=entropy_mult,
        num_time_steps=num_time_steps,
        num_sim_envs=num_sim_envs,
        max_buffer_size=max_buffer_size,
        min_buffer_size=min_buffer_size,
        window_length=window_length,
        burn_in_length=burn_in_length,
        num_epochs=num_epochs,
        num_updates_per_epoch=num_updates_per_epoch,
        batch_size=batch_size,
        num_design_samples=num_design_samples,
        policy_lr=policy_lr,
        critic_lr=critic_lr,
        polyak_lr=polyak_lr,
        entropy_lr=entropy_lr,
        entropy_decay=entropy_decay,
        callback=callback,
    )


def execute_policy(
    rng_key: Array,
    policy: Policy,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    *,
    alpha: float,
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
    impl = _route(policy, critics=None)
    return impl.execute_policy(
        rng_key=rng_key,
        policy=policy,
        dynamics=dynamics,
        reward_fn=reward_fn,
        alpha=alpha,
        num_time_steps=num_time_steps,
        num_sim_envs=num_sim_envs,
        stochastic=stochastic,
    )
