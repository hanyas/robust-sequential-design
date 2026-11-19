"""Prior-power conventions shared by information rewards and inference."""

from __future__ import annotations

from typing import Literal

from jax import Array

Objective = Literal["sibson", "arimoto"]


def validate_objective(objective: Objective) -> Objective:
    """Validate the information-objective convention.

    Args:
        objective: Objective
            Objective name, either ``"sibson"`` or ``"arimoto"``. Unsupported
            names raise ``ValueError``.

    Returns:
        Objective
            The validated objective name.
    """
    if objective not in ("sibson", "arimoto"):
        raise ValueError("objective must be 'sibson' or 'arimoto'")
    return objective


def prior_power(alpha: float, objective: Objective = "sibson") -> float:
    """Prior exponent in the tilted posterior target.

    Args:
        alpha: float
            Information-objective robustness parameter.
        objective: Objective
            Sibson tempers only the likelihood; Arimoto tempers both the
            prior and the likelihood.

    Returns:
        float
            One for Sibson, or ``alpha`` for Arimoto.
    """
    validate_objective(objective)
    return alpha if objective == "arimoto" else 1.0


def tilted_log_density(
    log_prior: Array,
    log_likelihood: Array,
    alpha: float,
    objective: Objective = "sibson",
) -> Array:
    """Unnormalised log-density of the tilted posterior target.

    Args:
        log_prior: Array
            Ordinary log-prior density at the evaluation points.
        log_likelihood: Array
            Accumulated log-likelihood at the same points, broadcastable
            with ``log_prior``.
        alpha: float
            Information-objective robustness parameter.
        objective: Objective
            Sibson tempers only the likelihood; Arimoto tempers both the
            prior and the likelihood.

    Returns:
        Array
            Tilted log-density with the broadcast shape of the inputs.
            The supplied log-prior and log-likelihood arrays are unmodified.
    """
    return prior_power(alpha, objective) * log_prior + alpha * log_likelihood


def nominal_log_correction(
    log_prior: Array,
    log_likelihood: Array,
    alpha: float,
    objective: Objective = "sibson",
) -> Array:
    """Log-weight correction from a tilted target to the ordinary posterior.

    Args:
        log_prior: Array
            Ordinary log-prior density at the evaluation points.
        log_likelihood: Array
            Accumulated log-likelihood at the same points, broadcastable
            with ``log_prior`` when using Arimoto.
        alpha: float
            Information-objective robustness parameter of the tilted target.
        objective: Objective
            Must match the tilted target. Arimoto also removes prior
            tempering.

    Returns:
        Array
            Additive correction to the tilted log-weights, before
            normalisation. Has the shape of ``log_likelihood`` for Sibson
            or the broadcast shape of both inputs for Arimoto.
    """
    validate_objective(objective)
    history = log_likelihood + log_prior if objective == "arimoto" else log_likelihood
    return (1.0 - alpha) * history
