"""Exact and accelerated evaluation for linear-Gaussian models."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol

import jax
import jax.numpy as jnp
from jax import Array

from robayesed.evaluation.core import log_report_gain
from robayesed.inference.kalman import initialize_kalman_belief
from robayesed.inference.kalman import update_kalman_belief
from robayesed.objectives import Objective
from robayesed.objectives import validate_objective
from robayesed.types import GaussianLikelihood
from robayesed.types import KalmanBelief


class GaussianPrior(Protocol):
    """Gaussian prior interface needed by the exact reporting backend."""

    @property
    def mean(self) -> Array:
        """Prior mean."""
        ...

    @property
    def cov(self) -> Array:
        """Prior covariance."""
        ...

    def to_belief(self) -> KalmanBelief:
        """Return the prior as a Kalman belief."""
        ...


def path_quadratic_statistics(
    likelihood: GaussianLikelihood,
    observations: Array,
    designs: Array,
    reference_parameter: Array,
) -> tuple[Array, Array]:
    """Reduce linear-Gaussian path likelihoods to centered quadratics.

    Up to a trajectory-only constant, the path log-likelihood at offset ``delta`` from ``reference_parameter`` is
    ``delta @ linear - 0.5 * delta @ quadratic @ delta``.

    Args:
        likelihood: GaussianLikelihood
            Linear-Gaussian observation model.
        observations: Array
            Observation paths, shape (N, T + 1, obs_dim).
        designs: Array
            Design paths, shape (N, T, design_dim).
        reference_parameter: Array
            Centering parameter, shape (P,).

    Returns:
        tuple[Array, Array]
            ``(quadratic, linear)`` with shapes (N, P, P) and (N, P).
    """
    observations = jnp.asarray(observations)
    designs = jnp.asarray(designs)
    reference_parameter = jnp.asarray(reference_parameter)
    if observations.ndim != 3 or designs.ndim != 3:
        raise ValueError("observations and designs must be batched paths")
    if observations.shape[0] != designs.shape[0]:
        raise ValueError("observations and designs must have the same batch size")
    if observations.shape[1] != designs.shape[1] + 1:
        raise ValueError("observations must contain one more step than designs")
    if observations.shape[2] != likelihood.obs_dim:
        raise ValueError(f"observations must have trailing dimension {likelihood.obs_dim}")
    if designs.shape[2] != likelihood.design_dim:
        raise ValueError(f"designs must have trailing dimension {likelihood.design_dim}")
    if reference_parameter.shape != (likelihood.param_dim,):
        raise ValueError(f"reference_parameter must have shape ({likelihood.param_dim},)")

    current_observations = observations[:, :-1]
    next_observations = observations[:, 1:]
    statistics = jax.vmap(jax.vmap(likelihood.statistics))
    observation_matrices, offsets, noise_covariances = statistics(
        current_observations,
        designs,
    )
    centered_residuals = (
        next_observations - offsets - jnp.einsum("ntop,p->nto", observation_matrices, reference_parameter)
    )
    precision_times_matrices = jnp.linalg.solve(
        noise_covariances,
        observation_matrices,
    )
    precision_times_residuals = jnp.linalg.solve(
        noise_covariances,
        centered_residuals[..., None],
    )[..., 0]
    quadratic = jnp.einsum(
        "ntop,ntoq->npq",
        observation_matrices,
        precision_times_matrices,
    )
    linear = jnp.einsum(
        "ntop,nto->np",
        observation_matrices,
        precision_times_residuals,
    )
    return quadratic, linear


@jax.jit
def _estimate_pointwise_spce_batch(
    quadratic: Array,
    linear: Array,
    true_parameters: Array,
    contrast_parameters: Array,
    reference_parameter: Array,
) -> Array:
    """Pointwise sPCE of one trajectory batch from its centered quadratic statistics."""
    true_delta = true_parameters - reference_parameter
    contrast_delta = contrast_parameters - reference_parameter
    true_scores = jnp.einsum("np,np->n", linear, true_delta) - 0.5 * jnp.einsum(
        "np,npq,nq->n",
        true_delta,
        quadratic,
        true_delta,
    )
    contrast_scores = jnp.einsum("np,kp->nk", linear, contrast_delta) - 0.5 * jnp.einsum(
        "kp,npq,kq->nk",
        contrast_delta,
        quadratic,
        contrast_delta,
    )
    denominator = jnp.logaddexp(
        true_scores,
        jax.nn.logsumexp(contrast_scores, axis=1),
    )
    num_parameter_samples = contrast_parameters.shape[0] + 1
    return true_scores - denominator + jnp.log(float(num_parameter_samples))


def estimate_pointwise_spce(
    likelihood: GaussianLikelihood,
    true_parameters: Array,
    observations: Array,
    designs: Array,
    contrast_parameters: Array,
    *,
    reference_parameter: Array,
    trajectory_batch_size: int = 64,
) -> Array:
    """Estimate pointwise sPCE efficiently for fixed linear-Gaussian paths.

    Args:
        likelihood: GaussianLikelihood
            Linear-Gaussian observation model.
        true_parameters: Array
            Generating parameters, shape (N, P).
        observations: Array
            Observation paths, shape (N, T + 1, obs_dim).
        designs: Array
            Design paths, shape (N, T, design_dim).
        contrast_parameters: Array
            Shared prior sample bank, shape (K - 1, P); each generating parameter supplies the K-th term.
        reference_parameter: Array
            Centering parameter of the quadratic statistics, shape (P,).
        trajectory_batch_size: int
            Trajectories per evaluation batch.

    Returns:
        Array
            Pointwise sPCE values, shape (N,).
    """
    true_parameters = jnp.asarray(true_parameters)
    contrast_parameters = jnp.asarray(contrast_parameters)
    reference_parameter = jnp.asarray(reference_parameter)
    if true_parameters.ndim != 2:
        raise ValueError("true_parameters must have shape (N, P)")
    if true_parameters.shape[0] == 0:
        raise ValueError("at least one trajectory is required")
    if true_parameters.shape[1] != likelihood.param_dim:
        raise ValueError(f"true_parameters must have trailing dimension {likelihood.param_dim}")
    if contrast_parameters.ndim != 2 or contrast_parameters.shape[1] != likelihood.param_dim:
        raise ValueError(f"contrast_parameters must have shape (K - 1, {likelihood.param_dim})")
    if contrast_parameters.shape[0] < 1:
        raise ValueError("at least one contrast parameter is required")
    if reference_parameter.shape != (likelihood.param_dim,):
        raise ValueError(f"reference_parameter must have shape ({likelihood.param_dim},)")
    if trajectory_batch_size <= 0:
        raise ValueError("trajectory_batch_size must be positive")
    if observations.shape[0] != true_parameters.shape[0] or designs.shape[0] != true_parameters.shape[0]:
        raise ValueError("parameters, observations, and designs must have the same batch size")

    quadratic, linear = path_quadratic_statistics(
        likelihood,
        observations,
        designs,
        reference_parameter,
    )
    chunks = []
    for start in range(0, true_parameters.shape[0], trajectory_batch_size):
        stop = min(start + trajectory_batch_size, true_parameters.shape[0])
        chunks.append(
            _estimate_pointwise_spce_batch(
                quadratic[start:stop],
                linear[start:stop],
                true_parameters[start:stop],
                contrast_parameters,
                reference_parameter,
            )
        )
    return jnp.concatenate(chunks)


def terminal_belief(
    prior: GaussianPrior,
    likelihood: GaussianLikelihood,
    observations: Array,
    designs: Array,
    *,
    alpha: float,
    objective: Objective = "sibson",
) -> KalmanBelief:
    """Reconstruct the terminal Gaussian report for the selected objective.

    Args:
        prior: GaussianPrior
            Gaussian prior.
        likelihood: GaussianLikelihood
            Linear-Gaussian observation model.
        observations: Array
            Observation paths, shape (N, T + 1, obs_dim).
        designs: Array
            Design paths, shape (N, T, design_dim).
        alpha: float
            Positive robustness parameter of the report.
        objective: Objective
            Objective whose tilted belief is tracked.

    Returns:
        KalmanBelief
            Alpha-tilted terminal beliefs with a leading batch axis N.
    """
    if not math.isfinite(alpha) or alpha <= 0.0:
        raise ValueError("alpha must be positive")
    observations = jnp.asarray(observations)
    designs = jnp.asarray(designs)
    if observations.ndim != 3 or designs.ndim != 3:
        raise ValueError("observations and designs must be batched paths")
    if observations.shape[0] != designs.shape[0]:
        raise ValueError("observations and designs must have the same batch size")
    if observations.shape[1] != designs.shape[1] + 1:
        raise ValueError("observations must contain one more step than designs")
    if observations.shape[2] != likelihood.obs_dim:
        raise ValueError(f"observations must have trailing dimension {likelihood.obs_dim}")
    if designs.shape[2] != likelihood.design_dim:
        raise ValueError(f"designs must have trailing dimension {likelihood.design_dim}")

    num_trajectories = observations.shape[0]
    initial = initialize_kalman_belief(prior, alpha=alpha, objective=objective)
    belief = KalmanBelief(
        mean=jnp.broadcast_to(initial.mean, (num_trajectories, *initial.mean.shape)),
        cov=jnp.broadcast_to(initial.cov, (num_trajectories, *initial.cov.shape)),
    )

    def update_one(
        current_belief: KalmanBelief,
        next_observation: Array,
        observation: Array,
        design: Array,
    ) -> KalmanBelief:
        return update_kalman_belief(
            alpha=alpha,
            belief=current_belief,
            likelihood=likelihood,
            next_observation=next_observation,
            observation=observation,
            design=design,
        )

    batched_update = jax.vmap(update_one)

    def step(
        current_belief: KalmanBelief,
        transition: tuple[Array, Array, Array],
    ) -> tuple[KalmanBelief, None]:
        next_observation, observation, design = transition
        return batched_update(current_belief, next_observation, observation, design), None

    posterior, _ = jax.lax.scan(
        step,
        belief,
        (
            jnp.swapaxes(observations[:, 1:], 0, 1),
            jnp.swapaxes(observations[:, :-1], 0, 1),
            jnp.swapaxes(designs, 0, 1),
        ),
    )
    return posterior


def gaussian_log_probability(values: Array, belief: KalmanBelief) -> Array:
    """Evaluate each batched Gaussian belief at its associated value.

    Args:
        values: Array
            Evaluation points, with the shape of ``belief.mean``.
        belief: KalmanBelief
            Batched Gaussian beliefs.

    Returns:
        Array
            Log-densities, shape ``values.shape[:-1]``.
    """
    values = jnp.asarray(values)
    if values.shape != belief.mean.shape:
        raise ValueError("values and belief means must have the same shape")
    differences = values - belief.mean
    precision = jnp.linalg.inv(belief.cov)
    quadratic = jnp.einsum(
        "...i,...ij,...j->...",
        differences,
        precision,
        differences,
    )
    log_determinant = jnp.linalg.slogdet(belief.cov)[1]
    dimension = values.shape[-1]
    return -0.5 * (dimension * jnp.log(2.0 * jnp.pi) + log_determinant + quadratic)


def log_report_gains(
    prior: GaussianPrior,
    likelihood: GaussianLikelihood,
    true_parameters: Array,
    observations: Array,
    designs: Array,
    *,
    alphas: Sequence[float],
    objective: Objective = "sibson",
) -> Array:
    """Return matched alpha-tilted minus nominal terminal log-densities at the generating parameters.

    All alphas are scored on the same trajectories and parameters.

    Args:
        prior: GaussianPrior
            Gaussian prior.
        likelihood: GaussianLikelihood
            Linear-Gaussian observation model.
        true_parameters: Array
            Generating parameters, shape (N, P).
        observations: Array
            Observation paths, shape (N, T + 1, obs_dim).
        designs: Array
            Design paths, shape (N, T, design_dim).
        alphas: Sequence[float]
            Positive reporting robustness parameters.
        objective: Objective
            Sibson tempers only the likelihood; Arimoto tempers prior and likelihood.

    Returns:
        Array
            Log gains, shape (len(alphas), N); higher is better.
    """
    validate_objective(objective)
    alphas = tuple(map(float, alphas))
    if not alphas:
        raise ValueError("alphas must be nonempty")
    if any(not math.isfinite(alpha) or alpha <= 0.0 for alpha in alphas):
        raise ValueError("alphas must be positive")

    ordinary = terminal_belief(
        prior,
        likelihood,
        observations,
        designs,
        alpha=1.0,
    )
    ordinary_scores = gaussian_log_probability(true_parameters, ordinary)
    gains = []
    for alpha in alphas:
        if alpha == 1.0:
            gains.append(jnp.zeros_like(ordinary_scores))
            continue
        report = terminal_belief(
            prior,
            likelihood,
            observations,
            designs,
            alpha=alpha,
            objective=objective,
        )
        report_scores = gaussian_log_probability(true_parameters, report)
        gains.append(log_report_gain(report_scores, ordinary_scores))
    return jnp.stack(gains)


__all__ = [
    "estimate_pointwise_spce",
    "gaussian_log_probability",
    "log_report_gains",
    "path_quadratic_statistics",
    "terminal_belief",
]
