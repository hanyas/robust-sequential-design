"""Assemble information-gain BAMDPs from complete state-space models."""

from __future__ import annotations

from typing import Callable

from jax import Array

from robayesed.envs.dynamics import KalmanBeliefDynamics
from robayesed.envs.dynamics import SMCBeliefDynamics
from robayesed.envs.types import BAMDP
from robayesed.envs.types import SSM
from robayesed.envs.types import LikelihoodT
from robayesed.envs.types import PriorT
from robayesed.inference.types import Kernel
from robayesed.inference.weights import systematic_resampling
from robayesed.objectives import Objective
from robayesed.objectives import validate_objective
from robayesed.types import GaussianLikelihood
from robayesed.types import KalmanBelief
from robayesed.types import SMCBelief


def create_smc_bamdp(
    ssm: SSM,
    *,
    kernel: Kernel,
    num_particles: int = 128,
    ess_threshold: float = 0.75,
    resample_fn: Callable[[Array, Array], Array] = systematic_resampling,
    objective: Objective = "sibson",
) -> BAMDP[SMCBelief]:
    """Wrap an SSM in particle belief dynamics and information-gain rewards.

    Args:
        ssm: SSM
            Likelihood, prior, and observation normalizer.
        kernel: Kernel
            Rejuvenation move kernel for the SMC belief.
        num_particles: int
            Number of belief particles.
        ess_threshold: float
            ESS fraction triggering the resample-move step.
        resample_fn: Callable[[Array, Array], Array]
            Resampling function for the belief particles.
        objective: Objective
            Information objective shared by inference and reward.

    Returns:
        BAMDP[SMCBelief]
            SMC belief dynamics with their robust info-gain reward, and the SSM's normalizer.
    """
    dynamics = SMCBeliefDynamics(
        prior=ssm.prior,
        likelihood=ssm.likelihood,
        kernel=kernel,
        ess_threshold=ess_threshold,
        resample_fn=resample_fn,
        num_particles=num_particles,
        objective=validate_objective(objective),
    )
    return BAMDP(dynamics=dynamics, normalizer=ssm.normalizer)


def create_kalman_bamdp(
    ssm: SSM[LikelihoodT, PriorT],
    *,
    objective: Objective = "sibson",
) -> BAMDP[KalmanBelief]:
    """Wrap a linear-Gaussian SSM in Kalman dynamics and analytic rewards.

    Args:
        ssm: SSM[LikelihoodT, PriorT]
            SSM whose likelihood provides ``statistics()`` and whose prior exposes ``mean``, ``cov``, ``to_belief()``.
        objective: Objective
            Information objective shared by inference and reward.

    Returns:
        BAMDP[KalmanBelief]
            Kalman belief dynamics with their closed-form robust info-gain reward, and the SSM's normalizer.
    """
    if not isinstance(ssm.likelihood, GaussianLikelihood):
        raise TypeError("Kalman inference requires a linear-Gaussian likelihood with statistics()")
    if not (
        hasattr(ssm.prior, "mean") and hasattr(ssm.prior, "cov") and callable(getattr(ssm.prior, "to_belief", None))
    ):
        raise TypeError("Kalman inference requires a Gaussian prior with mean, cov, and to_belief()")
    dynamics = KalmanBeliefDynamics(prior=ssm.prior, likelihood=ssm.likelihood, objective=validate_objective(objective))
    return BAMDP(dynamics=dynamics, normalizer=ssm.normalizer)
