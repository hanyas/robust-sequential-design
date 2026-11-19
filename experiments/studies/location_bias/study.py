"""Source-localization hooks: calibration-biased model, proposal and trajectory diagnostics."""

from __future__ import annotations

import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from experiments.studies.location_bias.likelihoods import create_location_likelihood
from robayesed.envs.models.location import create_location_ssm
from robayesed.envs.priors import GaussianPrior
from robayesed.envs.types import SSM
from robayesed.proposal.custom import make_cov_proposal

DEFAULT_CONFIG = Path(__file__).with_name("config.toml")
BENCHMARK = "location"
CONDITION_KEYS = ("bias", "biases")

# Likelihood variants explored before the paper, recorded at these inactive values in the
# saved configurations and checkpoint metadata; they are dropped from the canonical settings.
INACTIVE_SETTINGS = {"contamination_prob": 0.0, "outlier_scale": 2.0}


def model_settings(settings: dict) -> dict:
    """Canonical JSON-compatible likelihood and Gaussian-prior settings.

    Args:
        settings: dict
            Model or truth configuration section.

    Returns:
        dict
            Validated settings with defaults filled in; a zero bias is dropped and prior vectors have length four.
    """
    settings = dict(settings)
    for name, inactive in INACTIVE_SETTINGS.items():
        if name in settings and float(settings.pop(name)) != inactive:
            raise ValueError(f"{name} is not supported; only {inactive} is accepted")
    allowed = {"smoothing", "noise_scale", "exponent", "prior_mean", "prior_std", "observation_bias"}
    unknown = settings.keys() - allowed
    if unknown:
        raise ValueError(f"unknown location settings: {sorted(unknown)}")
    result = {"smoothing": 1e-4, "noise_scale": 0.5, "exponent": 2.0, "observation_bias": 0.0, **settings}
    for name in ("smoothing", "noise_scale", "exponent"):
        value = float(result[name])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
        result[name] = value
    bias = float(result["observation_bias"])
    if not math.isfinite(bias):
        raise ValueError("observation_bias must be finite")
    if bias == 0:
        result.pop("observation_bias")
    else:
        result["observation_bias"] = bias
    for name, default in (("prior_mean", 0.0), ("prior_std", 1.0)):
        value = np.asarray(result.get(name, default), dtype=float)
        if value.ndim == 0:
            value = np.full(4, value)
        if value.shape != (4,) or not np.all(np.isfinite(value)):
            raise ValueError(f"{name} must be a finite scalar or length-four vector")
        if name == "prior_std" and not np.all(value > 0):
            raise ValueError("prior_std must be positive")
        result[name] = value.tolist()
    return result


def create_model(settings: dict) -> SSM:
    """Build the location model with a Gaussian prior and, for a nonzero bias, the biased likelihood.

    Args:
        settings: dict
            Model or truth settings.

    Returns:
        SSM
            Prior, likelihood and observation normalizer.
    """
    settings = model_settings(settings)
    prior = GaussianPrior(
        mean=jnp.asarray(settings["prior_mean"]),
        cov=jnp.diag(jnp.asarray(settings["prior_std"]) ** 2),
    )
    model = create_location_ssm(noise_scale=settings["noise_scale"], exponent=settings["exponent"], prior=prior)
    return model._replace(
        likelihood=create_location_likelihood(
            smoothing=settings["smoothing"],
            noise_scale=settings["noise_scale"],
            exponent=settings["exponent"],
            observation_bias=settings.get("observation_bias", 0.0),
        )
    )


def make_proposal(scale: float):
    """Random-walk proposal scaled by the weighted particle covariance."""
    return make_cov_proposal(scale=scale)


def deployment_condition(model: dict, truth: dict) -> float:
    """Calibration bias of the truth, the only setting allowed to differ from the assumed model.

    Args:
        model: dict
            Assumed model settings.
        truth: dict
            True-process settings.

    Returns:
        float
            The nonzero observation bias of the truth.
    """
    model, truth = model_settings(model), model_settings(truth)
    bias = truth.pop("observation_bias", 0.0)
    if bias == 0 or "observation_bias" in model or truth != model:
        raise ValueError("the truth must differ from the assumed model only by a nonzero observation bias")
    return bias


def trajectory_diagnostics(model: SSM, trajectory) -> tuple[dict, dict]:
    """Summarize source distances, design radii and true-model residuals of deployed trajectories.

    Args:
        model: SSM
            Deployment model.
        trajectory
            Simulated trajectories.

    Returns:
        tuple[dict, dict]
            Summary statistics, and per-trajectory arrays including ``true_standardized_residuals``.
    """
    likelihood = model.likelihood
    locations = likelihood._bijector().forward(trajectory.designs)
    sources = trajectory.parameters.reshape(-1, likelihood.num_sources, likelihood.design_dim)
    nearest = jnp.min(jnp.linalg.norm(locations[:, :, None] - sources[:, None], axis=-1), axis=-1)

    def distribution_moments(theta, observations, designs):
        def at_step(observation, design):
            distribution = likelihood._dist(theta, observation, design)
            return distribution.mean(), distribution.stddev()

        return jax.vmap(at_step)(observations, designs)

    means, scales = jax.vmap(distribution_moments)(
        trajectory.parameters, trajectory.observations[:, :-1], trajectory.designs
    )
    residuals = (trajectory.observations[:, 1:, 0] - means) / scales
    locations, nearest, residuals = map(np.asarray, (locations, nearest, residuals))
    summary = {
        "nearest_source_distance_mean_by_stage": nearest.mean(axis=0).tolist(),
        "nearest_source_distance_quantiles_10_50_90_by_stage": np.quantile(nearest, [0.1, 0.5, 0.9], axis=0).tolist(),
        "physical_design_radius_mean_by_stage": np.linalg.norm(locations, axis=-1).mean(axis=0).tolist(),
        "true_standardized_residual_mean": float(residuals.mean()),
        "true_standardized_residual_std": float(residuals.std()),
    }
    arrays = {
        "physical_designs": locations,
        "nearest_source_distance": nearest,
        "true_standardized_residuals": residuals,
    }
    return summary, arrays
