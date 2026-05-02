"""
Public dispatcher for risk-sensitive soft policy-critic on the BA-MDP.
"""

from __future__ import annotations

from rsed.bamdp import _rsac_belief
from rsed.bamdp import _rsac_history
from rsed.bamdp import _rsac_pooled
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
        return _rsac_history
    raise TypeError(
        f"unsupported policy type {type(policy).__name__}; expected one of "
        "BeliefGaussPolicy, PooledHistoryGaussPolicy, RecurrentHistoryGaussPolicy."
    )


def actor_critic(
    rng_key: PRNGKey,
    policy: Policy,
    critics: Critic,
    targets: Critic,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    num_time_steps: int,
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
        policy: BeliefGaussPolicy | PooledHistoryGaussPolicy | RecurrentHistoryGaussPolicy
            Online policy, mutated in place.
        critics: BeliefCriticEnsemble | PooledHistoryCriticEnsemble | RecurrentHistoryCriticEnsemble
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
        policy=policy,
        critics=critics,
        targets=targets,
        dynamics=dynamics,
        reward_fn=reward_fn,
        num_time_steps=num_time_steps,
        **kwargs,
    )


def execute_policy(
    rng_key: PRNGKey,
    alpha: float,
    policy: Policy,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    num_time_steps: int,
    num_sim_envs: int,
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
        policy: BeliefGaussPolicy | PooledHistoryGaussPolicy | RecurrentHistoryGaussPolicy
            Policy used to sample designs.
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
            ``observations``, ``designs``, ``rewards`` as JAX arrays.
    """
    impl = _route(policy, critics=None)
    return impl.execute_policy(
        rng_key=rng_key,
        alpha=alpha,
        policy=policy,
        dynamics=dynamics,
        reward_fn=reward_fn,
        num_time_steps=num_time_steps,
        num_sim_envs=num_sim_envs,
        stochastic=stochastic,
    )
