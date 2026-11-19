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
from experiments.studies.location_calibration_bias.likelihoods import (
    validate_source_amplitudes,
)
from robayesed.bamdp.schedules import cosine_entropy_schedule
from robayesed.bamdp.schedules import exponential_entropy_schedule
from robayesed.envs.factories import create_smc_bamdp
from robayesed.envs.models.location import create_location_ssm
from robayesed.envs.priors import GaussianPrior
from robayesed.inference.rwmh import create_random_walk_kernel
from robayesed.proposal.custom import make_cov_proposal
from robayesed.utils import load_module_state

DEFAULT_CONFIG = Path(__file__).with_name("config.toml")
CAMPAIGN_ROOT = ARTIFACT_ROOT / "location_calibration_bias" / "campaigns"


def entropy_settings(config: dict) -> dict:
    """Resolve learned target decay, retaining historical coefficient schedules."""
    settings = dict(config["entropy"])
    if "mode" in settings and "schedule" in settings:
        raise ValueError("choose entropy.mode or the historical entropy.schedule, not both")
    mode = settings.pop("mode", settings.pop("schedule", "learned"))
    if mode in ("cosine", "exponential"):
        factory = {"cosine": cosine_entropy_schedule, "exponential": exponential_entropy_schedule}[mode]
        return dict(entropy_schedule=factory(**settings), entropy_learning_rate=None, entropy_decay_rate=0.0)
    if mode not in ("learned", "constant"):
        raise ValueError("entropy mode must be learned, constant, cosine, or exponential")
    allowed = {"init_value", "learning_rate", "decay_rate"} if mode == "learned" else {"init_value"}
    if settings.keys() - allowed:
        raise ValueError(f"unsupported {mode} entropy settings: {sorted(settings.keys() - allowed)}")
    initial = float(settings.get("init_value", 0.2))
    rate = float(settings.get("learning_rate", 1e-4)) if mode == "learned" else None
    decay = float(settings.get("decay_rate", 0.0007)) if mode == "learned" else 0.0
    if not math.isfinite(initial) or initial <= 0:
        raise ValueError("entropy.init_value must be finite and positive")
    if rate is not None and (not math.isfinite(rate) or rate <= 0):
        raise ValueError("entropy.learning_rate must be finite and positive")
    if not math.isfinite(decay) or decay < 0:
        raise ValueError("entropy.decay_rate must be finite and nonnegative")
    return dict(entropy_init_mult=initial, entropy_learning_rate=rate, entropy_decay_rate=decay)


def override_bias(config: dict, bias: float | None) -> dict:
    """Apply a deployment/oracle bias without changing the assumed model."""
    result = copy.deepcopy(config)
    if bias is not None:
        result["truth"]["observation_bias"] = float(bias)
    configured_policy_specs(result)
    return result


def objectives_compatible(recorded: str, requested: str, alpha: float) -> bool:
    """Sibson and Arimoto share their exact alpha=1 training objective."""
    return (
        recorded in ("sibson", "arimoto")
        and requested in ("sibson", "arimoto")
        and (recorded == requested or alpha == 1.0)
    )


@dataclass(frozen=True)
class PolicySpec:
    policy_id: str
    role: str
    alpha: float
    train_model: dict


def model_settings(settings: dict) -> dict:
    """Canonical JSON-compatible fixed likelihood and Gaussian-prior settings."""
    allowed = {
        "smoothing",
        "noise_scale",
        "exponent",
        "prior_mean",
        "prior_std",
        "contamination_prob",
        "outlier_scale",
        "radial_noise_scale",
        "observation_bias",
        "source_amplitudes",
    }
    unknown = settings.keys() - allowed
    if unknown:
        raise ValueError(f"unknown location settings: {sorted(unknown)}")
    result = {
        "smoothing": 1e-4,
        "noise_scale": 0.5,
        "exponent": 2.0,
        "contamination_prob": 0.0,
        "outlier_scale": 2.0,
        "radial_noise_scale": 0.0,
        "observation_bias": 0.0,
        **settings,
    }
    for name in ("smoothing", "noise_scale", "exponent", "outlier_scale"):
        value = float(result[name])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
        result[name] = value
    probability = float(result["contamination_prob"])
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("contamination_prob must be finite and in [0, 1]")
    result["contamination_prob"] = probability
    radial_scale = float(result["radial_noise_scale"])
    if not math.isfinite(radial_scale) or radial_scale < 0:
        raise ValueError("radial_noise_scale must be finite and nonnegative")
    if radial_scale > 0 and probability > 0:
        raise ValueError("nonzero radial_noise_scale and contamination_prob cannot be combined")
    bias = float(result["observation_bias"])
    if not math.isfinite(bias):
        raise ValueError("observation_bias must be finite")
    if bias != 0 and (radial_scale > 0 or probability > 0):
        raise ValueError("nonzero observation_bias cannot be combined with radial_noise_scale or contamination_prob")
    amplitudes = validate_source_amplitudes(result.get("source_amplitudes", (1.0, 1.0)))
    if amplitudes != (1.0, 1.0) and (bias != 0 or radial_scale > 0 or probability > 0):
        raise ValueError("nondefault source_amplitudes cannot be combined with bias, radial noise, or contamination")
    # Keep the exact pre-extension canonical dictionary for ordinary models;
    # existing immutable checkpoint metadata compares this dictionary exactly.
    if radial_scale == 0:
        result.pop("radial_noise_scale")
    else:
        result["radial_noise_scale"] = radial_scale
    if bias == 0:
        result.pop("observation_bias")
    else:
        result["observation_bias"] = bias
    if amplitudes == (1.0, 1.0):
        result.pop("source_amplitudes", None)
    else:
        result["source_amplitudes"] = list(amplitudes)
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
    """Monitoring is separate from the scientific training/checkpoint settings.

    Older configs without these sections retain their original file-only,
    final-evaluation behavior. The current TOML explicitly enables monitoring.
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
    settings = model_settings(settings)
    model = create_location_ssm(**_model_kwargs(settings))
    return model._replace(
        likelihood=create_location_likelihood(
            source_amplitudes=settings.get("source_amplitudes", (1.0, 1.0)),
            **{
                name: settings.get(name, 0.0)
                for name in (
                    "smoothing",
                    "noise_scale",
                    "exponent",
                    "contamination_prob",
                    "outlier_scale",
                    "radial_noise_scale",
                    "observation_bias",
                )
            },
        )
    )


def create_env(config: dict, spec: PolicySpec):
    """Nominal/robust never receive truth settings; oracle uses truth throughout."""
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
    """Build a policy from its architecture and seed, without training state."""
    if rngs is None:
        rngs = nnx.Rngs(config["experiment"]["seed"])
    return pooling_policy(policy_settings(config["policy"]), model, tokenizer="pair", rngs=rngs)


def load_policy(config: dict, spec: PolicySpec, run_dir: Path | str):
    """Load a completed final or intermediate snapshot with training provenance.

    Changing deployment truth is allowed for nominal/robust sensitivity sweeps;
    changing any setting used to train this policy is rejected.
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
        if metadata.get(name) != value:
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


def planned_tasks(*, config_path: Path | None, campaign: Path, kind: str, source_root: Path | None = None):
    """Enumerate the configured alpha policies and calibration-aware oracle."""
    from experiments.shared.tasks import training_task

    if kind == "finetune" or source_root is not None:
        raise ValueError("this study trains fresh policies")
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
