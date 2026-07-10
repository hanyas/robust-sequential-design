"""Public entry points for risk-sensitive soft actor-critic on the BA-MDP."""

from __future__ import annotations

from typing import Callable

from jax import Array

from rsed.bamdp import _rsac_loop
from rsed.bamdp._rsac_belief import BeliefRepresentation
from rsed.bamdp._rsac_core import Representation
from rsed.bamdp._rsac_pooling import PoolingRepresentation
from rsed.bamdp._rsac_recurrent import RecurrentRepresentation
from rsed.critic import Critic
from rsed.critic import PoolingCriticEnsemble
from rsed.critic import RecurrentCriticEnsemble
from rsed.critic import SetCriticEnsemble
from rsed.policy import GaussPoolingPolicy
from rsed.policy import GaussRecurrentPolicy
from rsed.policy import GaussSetPolicy
from rsed.policy import Policy
from rsed.types import BAMDPReward
from rsed.types import BeliefDynamics


def _route(policy, critics) -> Representation:
    """Pick the state representation for a given ``(policy, critics)`` pair.

    Args:
        policy:
            Online policy instance; its concrete type selects the variant.
        critics:
            Online critic ensemble, or ``None``; validated against the
            policy's variant when given.

    Returns:
        Representation
            The state-representation strategy of the selected variant.
    """
    if isinstance(policy, GaussSetPolicy):
        if critics is not None and not isinstance(critics, SetCriticEnsemble):
            raise TypeError("GaussSetPolicy requires a SetCriticEnsemble; " f"got {type(critics).__name__}.")
        return BeliefRepresentation
    if isinstance(policy, GaussPoolingPolicy):
        if critics is not None and not isinstance(critics, PoolingCriticEnsemble):
            raise TypeError("GaussPoolingPolicy requires a PoolingCriticEnsemble; " f"got {type(critics).__name__}.")
        return PoolingRepresentation
    if isinstance(policy, GaussRecurrentPolicy):
        if critics is not None and not isinstance(critics, RecurrentCriticEnsemble):
            raise TypeError(
                "GaussRecurrentPolicy requires a RecurrentCriticEnsemble; " f"got {type(critics).__name__}."
            )
        return RecurrentRepresentation
    raise TypeError(
        f"unsupported policy type {type(policy).__name__}; expected one of "
        "GaussSetPolicy, GaussPoolingPolicy, GaussRecurrentPolicy."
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
) -> Policy:
    """Train a BA-MDP risk-sensitive SAC policy.

    Args:
        rng_key: Array
            Random key.
        policy: Policy
            Online policy, mutated in place. Its concrete type
            (``GaussSetPolicy`` / ``GaussPoolingPolicy`` /
            ``GaussRecurrentPolicy``) selects the variant.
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
        entropy_init_mult: float
            Initial value of the SAC entropy multiplier. With
            ``entropy_learning_rate=None`` this is also the fixed value used
            throughout training.
        num_time_steps: int
            Episode horizon ``T``.
        num_sim_envs: int
            Parallel envs ``N`` rolled out per epoch.
        max_buffer_size: int
            Replay-buffer capacity in episodes.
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
        num_updates: int
            Gradient updates per epoch.
        batch_size: int
            Samples per gradient step: episode windows for the recurrent
            variant, flat transitions for the belief / pooled variants.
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
            Adam learning rate for the SAC v2 dual update on
            ``log entropy_init_mult``. ``None`` keeps the multiplier fixed at
            ``entropy_init_mult``.
        entropy_decay_rate: float
            Per-epoch decrement applied to ``entropy_target``. Only takes
            effect when ``entropy_learning_rate`` is set.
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
            ``batch_size`` when ``None``.
        callback: Callable | None
            ``fn(epoch)`` called at the start of every training epoch and
            once more after the final epoch.

    Returns:
        Policy
            The trained online policy (same concrete type as the input
            ``policy``).
    """
    representation = _route(policy, critics)
    return _rsac_loop.train(
        rng_key=rng_key,
        policy=policy,
        critics=critics,
        targets=targets,
        dynamics=dynamics,
        reward_fn=reward_fn,
        representation=representation,
        alpha=alpha,
        discount=discount,
        entropy_init_mult=entropy_init_mult,
        num_time_steps=num_time_steps,
        num_sim_envs=num_sim_envs,
        max_buffer_size=max_buffer_size,
        min_buffer_size=min_buffer_size,
        window_length=window_length,
        burn_in_length=burn_in_length,
        num_epochs=num_epochs,
        num_updates=num_updates,
        batch_size=batch_size,
        num_design_samples=num_design_samples,
        policy_learning_rate=policy_learning_rate,
        critic_learning_rate=critic_learning_rate,
        polyak_learning_rate=polyak_learning_rate,
        entropy_learning_rate=entropy_learning_rate,
        entropy_decay_rate=entropy_decay_rate,
        max_gradient_norm=max_gradient_norm,
        proposal_learning_rate=proposal_learning_rate,
        proposal_batch_size=proposal_batch_size,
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
    representation = _route(policy, critics=None)
    return _rsac_loop.execute_policy(
        rng_key=rng_key,
        policy=policy,
        dynamics=dynamics,
        reward_fn=reward_fn,
        representation=representation,
        alpha=alpha,
        num_time_steps=num_time_steps,
        num_sim_envs=num_sim_envs,
        stochastic=stochastic,
    )
