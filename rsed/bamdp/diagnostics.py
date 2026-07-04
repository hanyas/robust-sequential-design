"""
Replicate-based diagnostics for the nested SMC sweep: the relative
variance of the log-evidence estimator and the inference gap it induces
on the Sibson objective.
"""

from __future__ import annotations

from typing import Callable

from jax import Array
from jax import random
import jax.numpy as jnp

from rsed.bamdp._smc_core import smc_for_bamdp
from rsed.inference.weights import systematic_resampling
from rsed.policy.types import RecurrentHistoryPolicy
from rsed.types import BAMDPReward
from rsed.types import BeliefDynamics


def relative_variance_gap(log_evidences: Array) -> Array:
    r"""Inference gap $\frac12 \log(\widehat S_2 / \widehat S_{1,1})$.

    With independent replicates $\widehat{\mathcal Z}^{(k)}$,
    $\widehat S_2 = \frac1K \sum_k (\widehat{\mathcal Z}^{(k)})^2$
    estimates the second moment and
    $\widehat S_{1,1} = \frac{2}{K(K-1)} \sum_{i<j}
    \widehat{\mathcal Z}^{(i)} \widehat{\mathcal Z}^{(j)}$ the squared
    mean, so the ratio measures the estimator's relative variance —
    zero for a perfect sampler, decreasing as inner-move proposals
    improve. Computed in shifted log-space for stability.

    Args:
        log_evidences: Array
            Independent log-evidence replicates, shape (K,) with K >= 2.

    Returns:
        Array
            Scalar gap estimate.
    """
    num_replicates = log_evidences.shape[0]
    shift = jnp.max(log_evidences)
    scaled = jnp.exp(log_evidences - shift)

    sum_scaled = jnp.sum(scaled)
    sum_squares = jnp.sum(scaled**2)

    log_s2 = jnp.log(sum_squares / num_replicates)
    pairwise = (sum_scaled**2 - sum_squares) / (num_replicates * (num_replicates - 1))
    log_s11 = jnp.log(pairwise)
    return 0.5 * (log_s2 - log_s11)


def estimate_inference_gap(
    rng_key: Array,
    policy: RecurrentHistoryPolicy,
    dynamics: BeliefDynamics,
    reward_fn: BAMDPReward,
    *,
    num_replicates: int,
    alpha: float,
    slew_rate: float = 0.0,
    entropy_mult: float = 0.0,
    num_time_steps: int,
    num_particles: int,
    ess_threshold: float = 0.75,
    resample_fn: Callable = systematic_resampling,
    stochastic: bool = True,
) -> dict[str, Array]:
    """Run independent nested-SMC replicates and summarise the log-evidence.

    The primary output is the relative-variance gap from
    :func:`relative_variance_gap`; the mean and standard deviation of
    the replicates track the estimator's stability — a move kernel that
    shifts the mean relative to a baseline kernel signals plug-in bias
    rather than variance reduction.

    Args:
        rng_key: Array
            Random key, split across replicates.
        policy: RecurrentHistoryPolicy
            Design policy (frozen during the sweeps).
        dynamics: BeliefDynamics
            Belief-conditioned transition object.
        reward_fn: BAMDPReward
            ``reward_fn(alpha, next_obs, belief, obs, design) -> g_t^alpha``.
        num_replicates: int
            Number of independent sweeps K (>= 2).
        alpha: float
            Robustness parameter in (0, 1).
        slew_rate: float
            Penalty on design changes.
        entropy_mult: float
            Per-step entropy bonus weight; keep 0.0 for unbiased
            evaluation.
        num_time_steps: int
            Number of experimental steps T.
        num_particles: int
            Number of history particles N per sweep.
        ess_threshold: float
            ESS threshold for history resampling.
        resample_fn: Callable
            Resampling function for history particles.
        stochastic: bool
            If True, sample designs from the policy; otherwise use the
            deterministic mean.

    Returns:
        dict[str, Array]
            ``log_evidences`` (K,), their ``mean`` and ``std``, and the
            relative-variance ``gap``.
    """
    log_evidences = []
    for replicate_key in random.split(rng_key, num_replicates):
        _, _, log_evidence, _, _ = smc_for_bamdp(
            rng_key=replicate_key,
            policy=policy,
            dynamics=dynamics,
            reward_fn=reward_fn,
            alpha=alpha,
            slew_rate=slew_rate,
            entropy_mult=entropy_mult,
            num_time_steps=num_time_steps,
            num_particles=num_particles,
            ess_threshold=ess_threshold,
            resample_fn=resample_fn,
            stochastic=stochastic,
        )
        log_evidences.append(log_evidence)

    log_evidences = jnp.stack(log_evidences)
    return {
        "log_evidences": log_evidences,
        "mean": jnp.mean(log_evidences),
        "std": jnp.std(log_evidences),
        "gap": relative_variance_gap(log_evidences),
    }
