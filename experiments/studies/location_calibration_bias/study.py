"""Calibration-bias models, policy roles and checkpoint loading."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import tomllib
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from flax import nnx

from experiments.shared.artifacts import ARTIFACT_ROOT
from experiments.shared.artifacts import verify_checksums
from experiments.shared.networks import build_policy as pooling_policy
from experiments.shared.networks import policy_settings
from experiments.studies.location_calibration_bias.likelihoods import (
    create_location_likelihood,
)
from robayesed.envs.factories import create_smc_bamdp
from robayesed.envs.models.location import create_location_ssm
from robayesed.envs.priors import GaussianPrior
from robayesed.inference.rwmh import create_random_walk_kernel
from robayesed.proposal.custom import make_cov_proposal
from robayesed.utils import load_module_state

DEFAULT_CONFIG = Path(__file__).with_name("config.toml")
CAMPAIGN_ROOT = ARTIFACT_ROOT / "location_calibration_bias" / "campaigns"


def entropy_settings(config: dict) -> dict:
    """Resolve the learned entropy multiplier and its decaying target entropy.

    Args:
        config: dict
            Study configuration with an ``entropy`` section.

    Returns:
        dict
            The ``entropy_init_mult``, ``entropy_learning_rate`` and ``entropy_decay_rate`` training arguments.
    """
    settings = dict(config["entropy"])
    if settings.pop("mode", "learned") != "learned":
        raise ValueError("entropy.mode must be learned")
    allowed = {"init_value", "learning_rate", "decay_rate"}
    if settings.keys() - allowed:
        raise ValueError(f"unsupported entropy settings: {sorted(settings.keys() - allowed)}")
    initial = float(settings.get("init_value", 0.2))
    rate = float(settings.get("learning_rate", 1e-4))
    decay = float(settings.get("decay_rate", 0.0007))
    if not math.isfinite(initial) or initial <= 0:
        raise ValueError("entropy.init_value must be finite and positive")
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("entropy.learning_rate must be finite and positive")
    if not math.isfinite(decay) or decay < 0:
        raise ValueError("entropy.decay_rate must be finite and nonnegative")
    return dict(entropy_init_mult=initial, entropy_learning_rate=rate, entropy_decay_rate=decay)


def override_bias(config: dict, bias: float | None) -> dict:
    """Apply a deployment/oracle bias without changing the assumed model.

    Args:
        config: dict
            Study configuration.
        bias: float | None
            Truth observation bias; ``None`` keeps the configured one.

    Returns:
        dict
            Validated copy of the configuration.
    """
    result = copy.deepcopy(config)
    if bias is not None:
        result["truth"]["observation_bias"] = float(bias)
    configured_policy_specs(result)
    return result


def objectives_compatible(recorded: str, requested: str, alpha: float) -> bool:
    """Check whether a checkpoint's training objective matches the requested one.

    Sibson and Arimoto share their exact alpha=1 training objective.

    Args:
        recorded: str
            Objective recorded with the checkpoint.
        requested: str
            Objective of the current configuration.
        alpha: float
            Robustness parameter of the policy.

    Returns:
        bool
            True when both objectives are Sibson or Arimoto and either agree or ``alpha == 1``.
    """
    return (
        recorded in ("sibson", "arimoto")
        and requested in ("sibson", "arimoto")
        and (recorded == requested or alpha == 1.0)
    )


@dataclass(frozen=True)
class PolicySpec:
    """Identity and training model of one configured policy.

    Attributes:
        policy_id: str
            Policy identifier: ``nominal``, ``robust_<alpha>`` or ``oracle``.
        role: str
            ``nominal``, ``robust`` or ``oracle``.
        alpha: float
            Robustness parameter; 1 for the nominal and oracle policies.
        train_model: dict
            Canonical settings of the model the policy is trained on.
    """

    policy_id: str
    role: str
    alpha: float
    train_model: dict


# Likelihood variants explored before the paper, recorded at these inactive
# values in saved configurations and checkpoint metadata. Only these values are
# accepted, and they are dropped from the canonical settings.
INACTIVE_SETTINGS = {
    "contamination_prob": 0.0,
    "outlier_scale": 2.0,
    "radial_noise_scale": 0.0,
    "source_amplitudes": [1.0, 1.0],
}


def model_settings(settings: dict) -> dict:
    """Canonical JSON-compatible fixed likelihood and Gaussian-prior settings.

    Args:
        settings: dict
            Model or truth configuration section.

    Returns:
        dict
            Validated settings with defaults filled in; a zero bias is dropped and prior vectors have length four.
    """
    settings = dict(settings)
    for name, inactive in INACTIVE_SETTINGS.items():
        if name in settings and np.asarray(settings.pop(name), dtype=float).tolist() != inactive:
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


def configured_policy_specs(config: dict) -> tuple[PolicySpec, ...]:
    """Enumerate the nominal, robust and oracle policies of a configuration.

    Args:
        config: dict
            Study configuration.

    Returns:
        tuple[PolicySpec, ...]
            The nominal policy, one robust policy per ``robust_alphas`` entry, then the oracle trained on
            the truth.
    """
    nominal = model_settings(config["model"])
    truth = model_settings(config["truth"])
    alphas = config["experiment"].get("robust_alphas", [0.8, 0.6])
    specs = [PolicySpec("nominal", "nominal", 1.0, nominal)]
    for value in alphas:
        alpha = float(value)
        if not math.isfinite(alpha) or not 0 < alpha < 1:
            raise ValueError("robust_alphas must lie strictly between zero and one")
        policy_id = "robust_" + str(alpha).replace(".", "p")
        specs.append(PolicySpec(policy_id, "robust", alpha, copy.deepcopy(nominal)))
    specs.append(PolicySpec("oracle", "oracle", 1.0, truth))
    if len({spec.policy_id for spec in specs}) != len(specs):
        raise ValueError("robust_alphas contains duplicates")
    return tuple(specs)


def read_config(path: Path | str) -> dict:
    """Load and validate a study configuration.

    Args:
        path: Path | str
            TOML configuration file.

    Returns:
        dict
            The parsed configuration.
    """
    with Path(path).open("rb") as stream:
        config = tomllib.load(stream)
    configured_policy_specs(config)
    if config["experiment"].get("objective", "sibson") not in ("sibson", "arimoto"):
        raise ValueError("experiment.objective must be sibson or arimoto")
    entropy_settings(config)
    seed = config["experiment"]["seed"]
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("experiment.seed must be an unsigned 32-bit integer")
    for section, names in (
        (
            "training",
            (
                "num_time_steps",
                "num_sim_envs",
                "num_learning_epochs",
                "num_shared_updates",
                "shared_batch_size",
                "max_buffer_size",
                "min_buffer_size",
                "num_design_samples",
            ),
        ),
        ("inference", ("num_particles", "num_mcmc_moves")),
    ):
        for name in names:
            if type(config[section][name]) is not int or config[section][name] < 1:
                raise ValueError(f"{section}.{name} must be a positive integer")
    if config["training"]["min_buffer_size"] > config["training"]["max_buffer_size"]:
        raise ValueError("min_buffer_size must not exceed max_buffer_size")
    monitoring_settings(config)
    return config


def monitoring_settings(config: dict) -> tuple[dict, dict]:
    """Resolve the evaluation-callback and logging settings, separate from the training settings.

    Missing sections give no periodic evaluation and no W&B logging.

    Args:
        config: dict
            Study configuration with optional ``callback`` and ``logging`` sections.

    Returns:
        tuple[dict, dict]
            Validated callback and logging settings.
    """
    callback = {"eval_every": 0, "num_eval_history_particles": 256}
    logging = {
        "use_wandb": False,
        "wandb_entity": "robust-sequential-design",
        "wandb_project": "design-bamdp",
        "wandb_group": "location-calibration-rsac",
        "wandb_mode": "online",
    }
    for name, settings in (("callback", callback), ("logging", logging)):
        supplied = config.get(name, {})
        if not isinstance(supplied, dict) or supplied.keys() - settings.keys():
            raise ValueError(f"unsupported {name} settings")
        settings.update(supplied)
    if type(callback["eval_every"]) is not int or callback["eval_every"] < 0:
        raise ValueError("callback.eval_every must be a nonnegative integer")
    if type(callback["num_eval_history_particles"]) is not int or callback["num_eval_history_particles"] < 1:
        raise ValueError("callback.num_eval_history_particles must be a positive integer")
    if type(logging["use_wandb"]) is not bool:
        raise ValueError("logging.use_wandb must be a boolean")
    for name in ("wandb_entity", "wandb_project", "wandb_group"):
        if not isinstance(logging[name], str) or not logging[name].strip():
            raise ValueError(f"logging.{name} must be a nonempty string")
    if logging["wandb_mode"] not in ("online", "offline", "disabled"):
        raise ValueError("logging.wandb_mode must be online, offline or disabled")
    return callback, logging


def _model_kwargs(settings: dict) -> dict:
    """Keyword arguments of ``create_location_ssm`` for the given settings."""
    settings = model_settings(settings)
    return {
        "noise_scale": settings["noise_scale"],
        "exponent": settings["exponent"],
        "prior": GaussianPrior(
            mean=jnp.asarray(settings["prior_mean"]),
            cov=jnp.diag(jnp.asarray(settings["prior_std"]) ** 2),
        ),
    }


def create_model(settings: dict):
    """Build the location model with a Gaussian prior and, when configured, a biased likelihood.

    Args:
        settings: dict
            Model or truth settings.

    Returns:
        SSM
            Prior, likelihood and observation normalizer.
    """
    settings = model_settings(settings)
    model = create_location_ssm(**_model_kwargs(settings))
    return model._replace(
        likelihood=create_location_likelihood(
            smoothing=settings["smoothing"],
            noise_scale=settings["noise_scale"],
            exponent=settings["exponent"],
            observation_bias=settings.get("observation_bias", 0.0),
        )
    )


def create_env(config: dict, spec: PolicySpec):
    """Build the SMC-belief BA-MDP that trains one policy.

    Nominal and robust policies never receive the truth settings; the oracle uses the truth throughout.

    Args:
        config: dict
            Study configuration.
        spec: PolicySpec
            Configured policy.

    Returns:
        BAMDP[SMCBelief]
            Training environment.
    """
    if spec not in configured_policy_specs(config):
        raise ValueError("policy specification disagrees with experiment configuration")
    inference = config["inference"]
    return create_smc_bamdp(
        create_model(spec.train_model),
        kernel=create_random_walk_kernel(
            proposal_fn=make_cov_proposal(scale=inference["rwmh_scale"]),
            num_moves=inference["num_mcmc_moves"],
        ),
        num_particles=inference["num_particles"],
        ess_threshold=inference["ess_threshold"],
        objective=config["experiment"].get("objective", "sibson"),
    )


SOURCE_MANIFEST = "source_manifest.json"


def build_policy(config: dict, model, *, rngs=None):
    """Build a policy from its architecture and seed, without training state.

    Args:
        config: dict
            Study configuration with ``policy`` and ``experiment`` sections.
        model
            Model providing the observation and design dimensions.
        rngs
            Parameter RNG keys, seeded from the training seed by default.

    Returns:
        GaussPoolingPolicy
            Untrained policy.
    """
    if rngs is None:
        rngs = nnx.Rngs(config["experiment"]["seed"])
    return pooling_policy(policy_settings(config["policy"]), model, rngs=rngs)


def load_policy(config: dict, spec: PolicySpec, run_dir: Path | str):
    """Load a completed final or intermediate snapshot with training provenance.

    The deployment truth may differ; any setting used to train the policy must match.

    Args:
        config: dict
            Study configuration.
        spec: PolicySpec
            Configured policy.
        run_dir: Path | str
            Checkpoint directory.

    Returns:
        GaussPoolingPolicy
            Policy with the saved weights.
    """
    run_dir = Path(run_dir)
    if spec not in configured_policy_specs(config):
        raise ValueError("policy specification disagrees with experiment configuration")
    if not (run_dir / "_SUCCESS").is_file():
        raise ValueError(f"incomplete checkpoint: {run_dir}")
    verify_checksums(run_dir)
    metadata = json.loads((run_dir / "results.json").read_text())
    if not objectives_compatible(
        metadata["config"]["experiment"].get("objective", "sibson"),
        config["experiment"].get("objective", "sibson"),
        spec.alpha,
    ):
        raise ValueError(f"checkpoint objective mismatch: {run_dir}")
    for name, value in {
        **asdict(spec),
        "training_seed": config["experiment"]["seed"],
        "training_dgp": spec.train_model,
    }.items():
        recorded = metadata.get(name)
        if name in ("train_model", "training_dgp") and isinstance(recorded, dict):
            recorded = model_settings(recorded)
        if recorded != value:
            raise ValueError(f"checkpoint {name} mismatch: {run_dir}")
    for section in ("training", "inference", "policy", "critic", "entropy"):
        if metadata["config"][section] != config[section]:
            raise ValueError(f"checkpoint {section} configuration mismatch: {run_dir}")
    if metadata.get("checkpoint_kind") not in ("intermediate", "final"):
        raise ValueError(f"invalid checkpoint kind: {run_dir}")
    # Legacy bundles did not include manifests. New bundles keep a local copy
    # in every snapshot so they remain independently movable and reviewable.
    manifest = metadata.get("source_manifest")
    if manifest is not None:
        if not isinstance(manifest, dict) or manifest.get("path") != SOURCE_MANIFEST:
            raise ValueError(f"invalid source manifest reference: {run_dir}")
        manifest_path = run_dir / SOURCE_MANIFEST
        if not manifest_path.is_file():
            raise ValueError(f"missing source manifest: {run_dir}")
        if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != manifest.get("sha256"):
            raise ValueError(f"source manifest checksum mismatch: {run_dir}")
    policy = build_policy(config, create_model(spec.train_model))
    load_module_state(run_dir / "policy.pkl", policy)
    return policy


def planned_tasks(*, config_path: Path | None, campaign: Path, kind: str):
    """Enumerate the configured alpha policies and calibration-aware oracle.

    Args:
        config_path: Path | None
            Configuration file, defaulting to the study's ``config.toml``.
        campaign: Path
            Campaign root.
        kind: str
            ``all``, ``policies`` (all but the oracle) or ``oracles``.

    Returns:
        tuple[Task, ...]
            One training task per seed and selected policy.
    """
    from experiments.shared.tasks import training_task

    path = config_path or DEFAULT_CONFIG
    config = read_config(path)
    seeds = config["experiment"].get("seeds", [config["experiment"]["seed"]])
    return tuple(
        training_task(
            study="location_calibration_bias",
            config=path,
            campaign=campaign,
            seed=seed,
            role=spec.role,
            alpha=spec.alpha,
            policy_id=spec.policy_id,
            scenario=f"observation bias {spec.train_model.get('observation_bias', 0):g}",
            arguments=["--seed", str(seed), "--policy-id", spec.policy_id],
        )
        for seed in seeds
        for spec in configured_policy_specs(config)
        if kind == "all" or (kind == "oracles") == (spec.role == "oracle")
    )
