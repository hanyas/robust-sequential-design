"""Structured configuration and explicit adapters for historical checkpoints."""

from __future__ import annotations

import copy
import tomllib
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Any
from typing import Literal
from typing import NotRequired
from typing import TypedDict
from typing import cast

from robayesed.objectives import Objective
from robayesed.objectives import validate_objective


def read_toml(path: Path) -> dict[str, Any]:
    """Read a study configuration, retaining its named sections."""
    with path.open("rb") as stream:
        return tomllib.load(stream)


class SweepSettings(TypedDict):
    """Fields in the sweep configuration section."""

    alphas: list[float]


PriorSettings = dict[str, Any]

ModelSettings = dict[str, Any]


class LoggingSettings(TypedDict):
    """Fields in the logging configuration section."""

    use_wandb: bool
    wandb_entity: str
    wandb_project: str
    wandb_group: str
    wandb_mode: Literal["online", "offline", "disabled", "shared"]


class SimulationSettings(TypedDict):
    """Fields in the simulation configuration section."""

    num_time_steps: int
    num_sim_envs: int


class IbisSettings(TypedDict):
    """Fields in the ibis configuration section."""

    num_belief_particles: int
    belief_ess_threshold: float
    num_kernel_moves: int
    rwmh_scale: float


class CallbackSettings(TypedDict):
    """Fields in the callback configuration section."""

    eval_every: int
    num_eval_history_particles: int
    num_eval_belief_particles: NotRequired[int]


class ReplaySettings(TypedDict):
    """Fields in the replay configuration section."""

    max_buffer_size: int
    min_buffer_size: int
    num_design_samples: int


class OptimizationSettings(TypedDict):
    """Fields in the optimization configuration section."""

    slew_rate: float
    discount: float
    num_learning_epochs: int
    num_shared_updates: int
    shared_batch_size: int
    policy_learning_rate: float
    num_critic_warmup_epochs: NotRequired[int]
    policy_update_interval: NotRequired[int]
    critic_learning_rate: float
    polyak_learning_rate: float
    max_gradient_norm: float


EntropySettings = dict[str, Any]


class PolicySettings(TypedDict):
    """Fields in the policy configuration section."""

    policy_encoder_hidden: list[int]
    policy_encoder_pooling: int
    policy_head_hidden: list[int]
    policy_init_log_std: float
    policy_min_log_std: float
    policy_max_log_std: float


class CriticSettings(TypedDict):
    """Fields in the critic configuration section."""

    critic_encoder_hidden: list[int]
    critic_encoder_pooling: int
    critic_head_hidden: list[int]
    critic_ensemble_size: int


class ExperimentSettings(TypedDict):
    """Fields in the experiment configuration section."""

    seeds: list[int]
    output_root: str
    objective: NotRequired[str]


RunSettings = dict[str, Any]


@dataclass
class RSACConfig:
    """Named settings shared by the linear and HTD RSAC studies."""

    sweep: SweepSettings = field(default_factory=lambda: cast(SweepSettings, {}))
    prior: PriorSettings = field(default_factory=lambda: cast(PriorSettings, {}))
    model: ModelSettings = field(default_factory=lambda: cast(ModelSettings, {}))
    logging: LoggingSettings = field(default_factory=lambda: cast(LoggingSettings, {}))
    simulation: SimulationSettings = field(default_factory=lambda: cast(SimulationSettings, {}))
    ibis: IbisSettings = field(default_factory=lambda: cast(IbisSettings, {}))
    callback: CallbackSettings = field(default_factory=lambda: cast(CallbackSettings, {}))
    replay: ReplaySettings = field(default_factory=lambda: cast(ReplaySettings, {}))
    optimization: OptimizationSettings = field(default_factory=lambda: cast(OptimizationSettings, {}))
    entropy: EntropySettings = field(default_factory=lambda: cast(EntropySettings, {}))
    policy: PolicySettings = field(default_factory=lambda: cast(PolicySettings, {}))
    critic: CriticSettings = field(default_factory=lambda: cast(CriticSettings, {}))
    experiment: ExperimentSettings = field(default_factory=lambda: cast(ExperimentSettings, {}))
    run: RunSettings = field(default_factory=lambda: cast(RunSettings, {}))


FIELD_SECTIONS = {
    "alphas": "sweep",
    "k_loc": "prior",
    "k_scale": "prior",
    "choice_noise_scale": "prior",
    "mean": "prior",
    "std": "prior",
    "lapse_prob": "model",
    "inner_exponent": "model",
    "outer_exponent": "model",
    "epsilon": "model",
    "training_lapse_prob": "model",
    "evaluation_lapse_prob": "model",
    "use_wandb": "logging",
    "wandb_entity": "logging",
    "wandb_project": "logging",
    "wandb_group": "logging",
    "wandb_mode": "logging",
    "num_time_steps": "simulation",
    "num_sim_envs": "simulation",
    "num_belief_particles": "ibis",
    "belief_ess_threshold": "ibis",
    "num_kernel_moves": "ibis",
    "rwmh_scale": "ibis",
    "eval_every": "callback",
    "num_eval_history_particles": "callback",
    "num_eval_belief_particles": "callback",
    "max_buffer_size": "replay",
    "min_buffer_size": "replay",
    "num_design_samples": "replay",
    "slew_rate": "optimization",
    "discount": "optimization",
    "num_learning_epochs": "optimization",
    "num_shared_updates": "optimization",
    "shared_batch_size": "optimization",
    "policy_learning_rate": "optimization",
    "num_critic_warmup_epochs": "optimization",
    "policy_update_interval": "optimization",
    "critic_learning_rate": "optimization",
    "polyak_learning_rate": "optimization",
    "max_gradient_norm": "optimization",
    "entropy_schedule": "entropy",
    "entropy_init_mult": "entropy",
    "entropy_final_mult": "entropy",
    "entropy_hold_epochs": "entropy",
    "entropy_decay_epochs": "entropy",
    "entropy_learning_rate": "entropy",
    "entropy_decay_rate": "entropy",
    "policy_encoder_hidden": "policy",
    "policy_encoder_pooling": "policy",
    "policy_head_hidden": "policy",
    "policy_init_log_std": "policy",
    "policy_min_log_std": "policy",
    "policy_max_log_std": "policy",
    "critic_encoder_hidden": "critic",
    "critic_encoder_pooling": "critic",
    "critic_head_hidden": "critic",
    "critic_ensemble_size": "critic",
    "seeds": "experiment",
    "output_root": "experiment",
}


def rsac_config(source: dict[str, Any]) -> RSACConfig:
    """Select known training sections without collapsing the source hierarchy."""
    values = copy.deepcopy(source["training"])
    unknown = values.keys() - (RSACConfig.__dataclass_fields__.keys() - {"run", "experiment"})
    if unknown:
        raise ValueError(f"unknown training sections: {sorted(unknown)}")
    return RSACConfig(experiment=copy.deepcopy(source["experiment"]), **values)


def checkpoint_config(values: dict[str, Any]) -> RSACConfig:
    """Adapt the flat metadata in historical linear and HTD checkpoints."""
    config = RSACConfig()
    for name, value in copy.deepcopy(values).items():
        section = FIELD_SECTIONS.get(name, "run")
        getattr(config, section)[name] = value
    return config


def checkpoint_values(config: RSACConfig) -> dict[str, Any]:
    """Write the established checkpoint schema at the persistence boundary."""
    values = {}
    for section in asdict(config).values():
        values.update(section)
    # Historical checkpoints did not store the training sweep.
    values.pop("alphas", None)
    return values


def resolved_config(config: RSACConfig) -> dict[str, Any]:
    """Return a serializable record that retains all configuration sections."""
    return asdict(config)


def information_objective(config: dict[str, Any]) -> Objective:
    """Resolve the explicitly configured information objective."""
    return validate_objective(config.get("objective", "sibson"))


def report_alphas(source: dict[str, Any]) -> tuple[float, ...]:
    """Select report orders independently of the policy-training sweep."""
    values = source.get("report", {}).get("alphas", source["training"]["sweep"]["alphas"][1:])
    output = tuple(map(float, values))
    if not output or len(set(output)) != len(output) or any(not 0 < a < 1 for a in output):
        raise ValueError("report.alphas must contain unique values in (0, 1)")
    return output
