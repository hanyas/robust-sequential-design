"""Assemble information-gain BAMDPs from complete state-space models."""

from __future__ import annotations

from typing import Callable
from typing import cast

from jax import Array

from robayesed.envs.dynamics import KalmanBeliefDynamics
from robayesed.envs.dynamics import SMCBeliefDynamics
from robayesed.envs.rewards import kalman_robust_info_gain_reward
from robayesed.envs.rewards import robust_info_gain_reward
from robayesed.envs.types import BAMDP
from robayesed.envs.types import SSM
from robayesed.envs.types import LikelihoodT
from robayesed.envs.types import Normalizer
from robayesed.envs.types import PriorT
from robayesed.inference.types import Kernel
from robayesed.inference.weights import systematic_resampling
from robayesed.objectives import Objective
from robayesed.objectives import validate_objective
from robayesed.types import BeliefDynamics
from robayesed.types import BeliefT
from robayesed.types import GaussianLikelihood
from robayesed.types import KalmanBelief
from robayesed.types import SMCBelief


def _assemble_information_bamdp(
    dynamics: BeliefDynamics[BeliefT],
    normalizer: Normalizer | None,
    *,
    objective: Objective,
) -> BAMDP[BeliefT]:
    """Bind the same objective and model to inference and information rewards."""
    objective = validate_objective(objective)
    if isinstance(dynamics, SMCBeliefDynamics):
        bamdp = BAMDP(
            dynamics=dynamics._replace(objective=objective),
            reward_fn=robust_info_gain_reward(dynamics.likelihood, objective=objective),
            normalizer=normalizer,
        )
    elif isinstance(dynamics, KalmanBeliefDynamics):
        bamdp = BAMDP(
            dynamics=dynamics._replace(objective=objective),
            reward_fn=kalman_robust_info_gain_reward(dynamics.likelihood, dynamics.prior, objective=objective),
            normalizer=normalizer,
        )
    else:
        raise TypeError("objective selection requires SMCBeliefDynamics or KalmanBeliefDynamics")
    # Each branch preserves the input dynamics' belief type; isinstance cannot
    # express that relationship to the generic BeliefT for the type checker.
    return cast(BAMDP[BeliefT], bamdp)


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
            SMC belief dynamics, robust info-gain reward, and the SSM's normalizer.
    """
    dynamics = SMCBeliefDynamics(
        prior=ssm.prior,
        likelihood=ssm.likelihood,
        kernel=kernel,
        ess_threshold=ess_threshold,
        resample_fn=resample_fn,
        num_particles=num_particles,
    )
    return _assemble_information_bamdp(dynamics, ssm.normalizer, objective=objective)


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
            Kalman belief dynamics, closed-form robust info-gain reward, and the SSM's normalizer.
    """
    if not isinstance(ssm.likelihood, GaussianLikelihood):
        raise TypeError("Kalman inference requires a linear-Gaussian likelihood with statistics()")
    if not (
        hasattr(ssm.prior, "mean") and hasattr(ssm.prior, "cov") and callable(getattr(ssm.prior, "to_belief", None))
    ):
        raise TypeError("Kalman inference requires a Gaussian prior with mean, cov, and to_belief()")
    dynamics = KalmanBeliefDynamics(prior=ssm.prior, likelihood=ssm.likelihood)
    return _assemble_information_bamdp(dynamics, ssm.normalizer, objective=objective)
