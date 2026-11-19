"""Study hooks, configuration, policy roles and checkpoint loading shared by the experiment stages."""

from __future__ import annotations

import copy
import hashlib
import importlib
import json
import math
import tomllib
from collections.abc import Callable
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from typing import Protocol
from typing import cast
from typing import runtime_checkable

from flax import nnx

from experiments.shared.artifacts import verify_checksums
from experiments.shared.networks import build_policy
from robayesed.envs.factories import create_smc_bamdp
from robayesed.envs.types import SSM
from robayesed.inference.rwmh import create_random_walk_kernel
from robayesed.objectives import validate_objective
from robayesed.utils import load_module_state

STUDIES = ("location_bias", "ces_contamination")
SOURCE_MANIFEST = "source_manifest.json"
CONFIG_SECTIONS = ("training", "inference", "policy", "critic", "entropy")


@runtime_checkable
class Study(Protocol):
    """Hooks a study module provides to the shared experiment stages.

    Attributes:
        DEFAULT_CONFIG: Path
            The study's ``config.toml``.
        BENCHMARK: str
            Short benchmark name used in run names and reports.
        CONDITION_KEY: str
            Report field holding the deployment condition.
    """

    DEFAULT_CONFIG: Path
    BENCHMARK: str
    CONDITION_KEY: str

    def model_settings(self, settings: dict) -> dict:
        """Canonical model settings, rejecting unsupported or active legacy options."""
        ...

    def create_model(self, settings: dict) -> SSM:
        """Prior, likelihood and observation normalizer of the given settings."""
        ...

    def make_proposal(self, scale: float) -> Callable:
        """Random-walk proposal used by the MCMC rejuvenation kernel."""
        ...

    def deployment_condition(self, model: dict, truth: dict) -> float | str:
        """Label of the misspecification between the assumed model and the truth."""
        ...

    def trajectory_diagnostics(self, model: SSM, trajectory: Any) -> tuple[dict, dict]:
        """Summary statistics and per-trajectory arrays of deployed trajectories."""
        ...


def load_study(name: str) -> Study:
    """Import a study module and check that it provides the study hooks.

    Args:
        name: str
            Study name, one of ``STUDIES``.

    Returns:
        Study
            The study module.
    """
    if name not in STUDIES:
        raise ValueError(f"unknown study {name!r}; expected one of {STUDIES}")
    module = importlib.import_module(f"experiments.studies.{name}.study")
    if not isinstance(module, Study):
        raise TypeError(f"experiments.studies.{name}.study does not provide the study hooks")
    return cast(Study, module)


def study_name(study: Study) -> str:
    """Name of a study module, e.g. ``location_bias``."""
    return getattr(study, "__name__").split(".")[-2]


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


def robust_policy_id(alpha: float) -> str:
    """Identifier of the robust policy at ``alpha``, e.g. ``robust_0p6``."""
    return "robust_" + str(alpha).replace(".", "p")


def checkpoint_name(spec: PolicySpec, objective: str) -> str:
    """Checkpoint directory of a policy: ``nominal``, ``oracle`` or ``<objective>_alpha_<alpha>``.

    The alpha = 1 policies are shared by both objectives.
    """
    return spec.policy_id if spec.alpha == 1.0 else spec.policy_id.replace("robust_", f"{objective}_alpha_")


def configured_policy_specs(study: Study, config: dict) -> tuple[PolicySpec, ...]:
    """Enumerate the nominal, robust and oracle policies of a configuration.

    Args:
        study: Study
            Study hooks.
        config: dict
            Study configuration.

    Returns:
        tuple[PolicySpec, ...]
            The nominal policy, one robust policy per ``robust_alphas`` entry, then the oracle trained on the truth.
    """
    nominal = study.model_settings(config["model"])
    truth = study.model_settings(config["truth"])
    specs = [PolicySpec("nominal", "nominal", 1.0, nominal)]
    for value in config["experiment"]["robust_alphas"]:
        alpha = float(value)
        if not math.isfinite(alpha) or not 0 < alpha < 1:
            raise ValueError("robust_alphas must lie strictly between zero and one")
        specs.append(PolicySpec(robust_policy_id(alpha), "robust", alpha, copy.deepcopy(nominal)))
    specs.append(PolicySpec("oracle", "oracle", 1.0, truth))
    if len({spec.policy_id for spec in specs}) != len(specs):
        raise ValueError("robust_alphas contains duplicates")
    return tuple(specs)


def deployment(study: Study, config: dict, *, control: bool = False) -> tuple[dict, tuple[PolicySpec, ...]]:
    """Deployment configuration and deployed policies of an evaluation.

    A clean control deploys under the assumed model, where the nominal policy is the oracle; the oracle checkpoint,
    trained on the misspecified truth, is not deployed.

    Args:
        study: Study
            Study hooks.
        config: dict
            Study configuration with a misspecified truth.
        control: bool
            Deploy under the assumed model instead of the truth.

    Returns:
        tuple[dict, tuple[PolicySpec, ...]]
            Configuration whose ``truth`` is the deployed process, and the deployed policies in order.
    """
    study.deployment_condition(config["model"], config["truth"])
    specs = configured_policy_specs(study, config)
    if not control:
        return config, specs
    control_config = {**config, "truth": copy.deepcopy(config["model"])}
    return control_config, tuple(spec for spec in specs if spec.role != "oracle")


def objectives_compatible(recorded: str, requested: str, alpha: float) -> bool:
    """Check whether a checkpoint's training objective serves the requested one.

    Sibson and Arimoto share their alpha = 1 training objective.

    Args:
        recorded: str
            Objective recorded with the checkpoint.
        requested: str
            Objective of the current configuration.
        alpha: float
            Robustness parameter of the policy.

    Returns:
        bool
            True when both are Sibson or Arimoto and either agree or ``alpha == 1``.
    """
    return (
        recorded in ("sibson", "arimoto")
        and requested in ("sibson", "arimoto")
        and (recorded == requested or alpha == 1.0)
    )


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


def monitoring_settings(config: dict) -> tuple[dict, dict]:
    """Resolve the evaluation-callback and logging settings.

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
        "wandb_group": "rsac",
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


def read_config(study: Study, path: Path | str | None = None, *, seed: int | None = None, objective: str | None = None):
    """Load and validate a study configuration, applying command-line overrides.

    Args:
        study: Study
            Study hooks.
        path: Path | str | None
            TOML configuration file; the study's default configuration when ``None``.
        seed: int | None
            Training seed overriding ``experiment.seed``.
        objective: str | None
            Objective overriding ``experiment.objective``.

    Returns:
        dict
            The validated configuration.
    """
    with Path(path or study.DEFAULT_CONFIG).open("rb") as stream:
        config = tomllib.load(stream)
    experiment = config["experiment"]
    if seed is not None:
        experiment["seed"] = seed
    if objective is not None:
        experiment["objective"] = objective
    validate_objective(experiment["objective"])
    if type(experiment["seed"]) is not int or not 0 <= experiment["seed"] < 2**32:
        raise ValueError("experiment.seed must be an unsigned 32-bit integer")
    configured_policy_specs(study, config)
    study.deployment_condition(config["model"], config["truth"])
    entropy_settings(config)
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


def create_env(study: Study, config: dict, spec: PolicySpec):
    """Build the SMC-belief BA-MDP that trains one policy.

    Nominal and robust policies never see the truth settings; the oracle trains on the truth.

    Args:
        study: Study
            Study hooks.
        config: dict
            Study configuration.
        spec: PolicySpec
            Configured policy.

    Returns:
        BAMDP[SMCBelief]
            Training environment.
    """
    if spec not in configured_policy_specs(study, config):
        raise ValueError("policy specification disagrees with experiment configuration")
    inference = config["inference"]
    return create_smc_bamdp(
        study.create_model(spec.train_model),
        kernel=create_random_walk_kernel(
            proposal_fn=study.make_proposal(inference["rwmh_scale"]),
            num_moves=inference["num_mcmc_moves"],
        ),
        num_particles=inference["num_particles"],
        ess_threshold=inference["ess_threshold"],
        objective=config["experiment"]["objective"],
    )


def check_training_record(study: Study, config: dict, spec: PolicySpec, record: dict, *, source: Path | str):
    """Check that a checkpoint's training record matches a configured policy trained at the full budget.

    The deployment truth may differ; every setting used to train the policy must match.

    Args:
        study: Study
            Study hooks.
        config: dict
            Study configuration.
        spec: PolicySpec
            Configured policy.
        record: dict
            The checkpoint's ``results.json``.
        source: Path | str
            Checkpoint or evaluation named in error messages.
    """
    if spec not in configured_policy_specs(study, config):
        raise ValueError("policy specification disagrees with experiment configuration")
    if not objectives_compatible(
        record["config"]["experiment"]["objective"], config["experiment"]["objective"], spec.alpha
    ):
        raise ValueError(f"checkpoint objective mismatch: {source}")
    expected = {**asdict(spec), "training_seed": config["experiment"]["seed"], "training_dgp": spec.train_model}
    for name, value in expected.items():
        recorded = record.get(name)
        if name in ("train_model", "training_dgp") and isinstance(recorded, dict):
            recorded = study.model_settings(recorded)
        if recorded != value:
            raise ValueError(f"checkpoint {name} mismatch: {source}")
    for section in CONFIG_SECTIONS:
        if record["config"][section] != config[section]:
            raise ValueError(f"checkpoint {section} configuration mismatch: {source}")
    if record.get("checkpoint_kind") != "final" or record.get("epoch") != config["training"]["num_learning_epochs"]:
        raise ValueError(f"checkpoint is not a full-budget final policy: {source}")


def load_policy(study: Study, config: dict, spec: PolicySpec, run_dir: Path | str):
    """Load a completed, full-budget checkpoint after checking its training provenance.

    Args:
        study: Study
            Study hooks.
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
    if not (run_dir / "_SUCCESS").is_file():
        raise ValueError(f"incomplete checkpoint: {run_dir}")
    verify_checksums(run_dir)
    metadata = json.loads((run_dir / "results.json").read_text())
    check_training_record(study, config, spec, metadata, source=run_dir)
    manifest = metadata.get("source_manifest")
    if not isinstance(manifest, dict) or manifest.get("path") != SOURCE_MANIFEST:
        raise ValueError(f"missing source manifest reference: {run_dir}")
    if hashlib.sha256((run_dir / SOURCE_MANIFEST).read_bytes()).hexdigest() != manifest.get("sha256"):
        raise ValueError(f"source manifest checksum mismatch: {run_dir}")
    policy = build_policy(config["policy"], study.create_model(spec.train_model), rngs=nnx.Rngs(config["experiment"]["seed"]))
    load_module_state(run_dir / "policy.pkl", policy)
    return policy
