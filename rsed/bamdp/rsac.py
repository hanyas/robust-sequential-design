"""
Public dispatcher for risk-sensitive soft policy-critic on the BA-MDP.

Routes ``actor_critic`` and ``execute_policy`` to one of three private
implementation modules based on the ``(policy, critics)`` type pair:

- ``(BeliefGaussPolicy, BeliefCriticEnsemble)`` -> ``_rsac_belief``
  (per-step off-policy SAC over a transition-flat belief buffer).
- ``(PooledGaussPolicy, PooledCriticEnsemble)`` -> ``_rsac_pooled``
  (set-encoder per-epoch rollout with flat-transition ``PooledBuffer``).
- ``(RecurrentGaussPolicy, RecurrentCriticEnsemble)`` -> ``_rsac_history``
  (recurrent per-epoch rollout with episode-based ``HistoryBuffer``).

Each variant has its own kwarg surface (e.g. only history takes
``window_length`` / ``burn_in_length``; only belief takes
``num_grad_steps_per_env_step``); the dispatcher just forwards
``**kwargs``. Mismatched kwargs surface as a ``TypeError`` from the
underlying impl. For variant-specific helpers
(``rollout_policy``, ``evaluate_target``, ``critic_loss``, etc.) reach
into the underscored modules directly.
"""

from __future__ import annotations

from rsed.bamdp import _rsac_belief
from rsed.bamdp import _rsac_history
from rsed.bamdp import _rsac_pooled
from rsed.critic import BeliefCriticEnsemble
from rsed.critic import PooledCriticEnsemble
from rsed.critic import RecurrentCriticEnsemble
from rsed.policy import BeliefGaussPolicy
from rsed.policy import PooledGaussPolicy
from rsed.policy import RecurrentGaussPolicy
from rsed.types import BAMDPReward
from rsed.types import BeliefDynamics
from rsed.types import PRNGKey


def _route(policy, critics):
    """Pick the implementation module for a given ``(policy, critics)`` pair.

    For ``execute_policy`` callers may pass ``critics=None``: the critic
    type isn't used by the rollout, only the policy type is.
    """
    if isinstance(policy, BeliefGaussPolicy):
        if critics is not None and not isinstance(critics, BeliefCriticEnsemble):
            raise TypeError("BeliefGaussPolicy requires a BeliefCriticEnsemble; " f"got {type(critics).__name__}.")
        return _rsac_belief
    if isinstance(policy, PooledGaussPolicy):
        if critics is not None and not isinstance(critics, PooledCriticEnsemble):
            raise TypeError("PooledGaussPolicy requires a PooledCriticEnsemble; " f"got {type(critics).__name__}.")
        return _rsac_pooled
    if isinstance(policy, RecurrentGaussPolicy):
        if critics is not None and not isinstance(critics, RecurrentCriticEnsemble):
            raise TypeError(
                "RecurrentGaussPolicy requires a RecurrentCriticEnsemble; " f"got {type(critics).__name__}."
            )
        return _rsac_history
    raise TypeError(
        f"unsupported policy type {type(policy).__name__}; expected one of "
        "BeliefGaussPolicy, PooledGaussPolicy, RecurrentGaussPolicy."
    )


def actor_critic(
    rng_key: PRNGKey,
    num_time_steps: int,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    policy,
    critics,
    targets,
    **kwargs,
):
    """Train a BA-MDP risk-sensitive SAC policy.

    Variant is selected from the type pair ``(policy, critics)``; all
    extra kwargs are forwarded to the underlying impl. See the per-impl
    ``actor_critic`` docstrings for variant-specific knobs.

    Args:
        rng_key: PRNGKey
            Random key.
        num_time_steps: int
            Episode horizon ``T``.
        dynamics: BeliefDynamics
            Belief-conditioned transition.
        reward_fn: BAMDPReward
            Per-step reward.
        policy: BeliefGaussPolicy | PooledGaussPolicy | RecurrentGaussPolicy
            Online policy, mutated in place.
        critics: BeliefCriticEnsemble | PooledCriticEnsemble | RecurrentCriticEnsemble
            Online critic ensemble, mutated in place.
        targets: same type as ``critics``
            Target critic ensemble, Polyak-averaged from ``critics``.
        **kwargs:
            Variant-specific knobs forwarded to the impl.

    Returns:
        The trained online policy (same type as the input ``policy``).
    """
    impl = _route(policy, critics)
    return impl.actor_critic(
        rng_key=rng_key,
        num_time_steps=num_time_steps,
        dynamics=dynamics,
        reward_fn=reward_fn,
        policy=policy,
        critics=critics,
        targets=targets,
        **kwargs,
    )


def execute_policy(
    rng_key: PRNGKey,
    policy,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    alpha: float,
    num_time_steps: int,
    num_episodes: int,
    *,
    stochastic: bool = True,
) -> dict:
    """Eval-only rollout, dispatched on the policy type.

    Returns a dict with ``observations`` / ``designs`` / ``rewards``.
    The pooled variant's ``designs`` has shape ``(N, T, design_dim)``
    (no leading zero) while the recurrent / belief variants prepend a
    zero design and produce ``(N, T+1, design_dim)``.

    Args:
        rng_key: PRNGKey
            Random key.
        policy: BeliefGaussPolicy | PooledGaussPolicy | RecurrentGaussPolicy
            Policy used to sample designs.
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
            ``observations``, ``designs``, ``rewards`` as JAX arrays.
    """
    impl = _route(policy, critics=None)
    return impl.execute_policy(
        rng_key=rng_key,
        policy=policy,
        dynamics=dynamics,
        reward_fn=reward_fn,
        alpha=alpha,
        num_time_steps=num_time_steps,
        num_episodes=num_episodes,
        stochastic=stochastic,
    )
