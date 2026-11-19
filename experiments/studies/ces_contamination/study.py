"""CES preference-elicitation hooks: rating model, proposal and trajectory diagnostics."""

from __future__ import annotations

import math
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from experiments.studies.ces_contamination.likelihoods import CESLikelihood
from robayesed.envs.models.elasticity import ElasticityPrior
from robayesed.envs.models.elasticity import make_elasticity_proposal
from robayesed.envs.types import SSM
from robayesed.envs.types import Normalizer

DEFAULT_CONFIG = Path(__file__).with_name("config.toml")
BENCHMARK = "ces"
CONDITION_KEYS = ("condition", "conditions")

# Response variants explored before the paper, recorded at these inactive values in the
# saved configurations and checkpoint metadata; they are dropped from the canonical settings.
INACTIVE_SETTINGS = {"logit_bias": 0.0, "contamination_prob": 0.0, "outlier_logit_scale": 8.0}


def model_settings(settings: dict) -> dict:
    """Canonical JSON-compatible CES likelihood and prior settings.

    Args:
        settings: dict
            Model or truth configuration section.

    Returns:
        dict
            Validated settings with defaults; continuous ratings omit ``rating_num_levels``.
    """
    settings = dict(settings)
    for name, inactive in INACTIVE_SETTINGS.items():
        if name in settings and float(settings.pop(name)) != inactive:
            raise ValueError(f"{name} is not supported; only {inactive} is accepted")
    defaults = dict(
        tau=0.005,
        u_log_loc=1.0,
        u_log_scale=3.0,
        rating_num_levels=0,
        rho_concentration=[1.0, 1.0],
        alpha_concentration=[1.0, 1.0, 1.0],
    )
    if settings.keys() - defaults.keys():
        raise ValueError(f"unknown CES settings: {sorted(settings.keys() - defaults.keys())}")
    result = {**defaults, **settings}
    for name in ("tau", "u_log_loc", "u_log_scale"):
        result[name] = float(result[name])
        if not math.isfinite(result[name]):
            raise ValueError(f"{name} must be finite")
    for name in ("tau", "u_log_scale"):
        if result[name] <= 0:
            raise ValueError(f"{name} must be positive")
    for name, length in (("rho_concentration", 2), ("alpha_concentration", 3)):
        values = np.asarray(result[name], dtype=float)
        if values.shape != (length,) or not np.all(np.isfinite(values) & (values > 0)):
            raise ValueError(f"invalid {name}")
        result[name] = values.tolist()
    if type(result["rating_num_levels"]) is not int or not (
        result["rating_num_levels"] == 0 or 2 <= result["rating_num_levels"] <= 1024
    ):
        raise ValueError("rating_num_levels must be zero or an integer in [2,1024]")
    # The continuous assumed response is recorded without a level count.
    if result["rating_num_levels"] == 0:
        result.pop("rating_num_levels")
    return result


def create_model(settings: dict) -> SSM:
    """Build the CES model from its prior and rating-likelihood settings.

    Args:
        settings: dict
            Model or truth settings.

    Returns:
        SSM
            Prior, likelihood and observation normalizer.
    """
    settings = model_settings(settings)
    prior = ElasticityPrior(
        rho_concentration=tuple(settings["rho_concentration"]),
        alpha_concentration=jnp.asarray(settings["alpha_concentration"]),
        u_log_loc=settings["u_log_loc"],
        u_log_scale=settings["u_log_scale"],
    )
    return SSM(
        prior=prior,
        likelihood=CESLikelihood(tau=settings["tau"], rating_num_levels=settings.get("rating_num_levels", 0)),
        normalizer=Normalizer(low=0.0, high=1.0),
    )


def make_proposal(scale: float):
    """Random-walk proposal in the unconstrained CES parameter space."""
    return make_elasticity_proposal(scale=scale)


def deployment_condition(model: dict, truth: dict) -> str:
    """Response misspecification of the truth: continuous assumed ratings, binary extreme ratings.

    Args:
        model: dict
            Assumed model settings.
        truth: dict
            True-process settings.

    Returns:
        str
            ``binary``.
    """
    model, truth = model_settings(model), model_settings(truth)
    levels = truth.pop("rating_num_levels", 0)
    if levels != 2 or "rating_num_levels" in model or truth != model:
        raise ValueError("the truth must differ from the assumed model only by binary (two-level) ratings")
    return "binary"


def trajectory_diagnostics(model: SSM, trajectory) -> tuple[dict, dict]:
    """Summarize basket distances and censored ratings of deployed trajectories.

    Args:
        model: SSM
            Deployment model.
        trajectory
            Simulated trajectories.

    Returns:
        tuple[dict, dict]
            Summary statistics, and per-trajectory arrays.
    """
    likelihood = model.likelihood
    physical = likelihood._base()._bijector().forward(trajectory.designs)
    ratings = np.asarray(trajectory.observations[:, 1:, 0])
    distances = np.asarray(jnp.linalg.norm(physical[..., :3] - physical[..., 3:], axis=-1))
    censored = (ratings <= likelihood.epsilon) | (ratings >= 1 - likelihood.epsilon)
    summary = {
        "basket_distance_mean_by_stage": distances.mean(axis=0).tolist(),
        "rating_censored_fraction_by_stage": censored.mean(axis=0).tolist(),
    }
    return summary, {"physical_designs": np.asarray(physical), "basket_distances": distances}
