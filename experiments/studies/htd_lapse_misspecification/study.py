"""HTD configurations, lapse scenarios, models and policy loading."""

from __future__ import annotations

import hashlib
import json
import math
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from flax import nnx

from experiments.shared.artifacts import checkpoint_directory
from experiments.shared.artifacts import verify_checksums
from experiments.shared.config import RSACConfig
from experiments.shared.config import checkpoint_config
from experiments.shared.config import information_objective
from experiments.shared.config import read_toml
from experiments.shared.config import rsac_config
from experiments.shared.networks import build_policy as pooling_policy
from experiments.shared.networks import policy_settings
from robayesed.bamdp import cosine_entropy_schedule
from robayesed.bamdp import exponential_entropy_schedule
from robayesed.envs import HTDPrior
from robayesed.envs import create_htd_bamdp
from robayesed.envs import create_htd_exponent_bamdp
from robayesed.envs import create_htd_ssm
from robayesed.inference import create_log_random_walk_kernel
from robayesed.inference import make_cov_proposal
from robayesed.utils import load_module_state

NOMINAL_LAPSE_PROB = 0.01


def validate_lapse_prob(value: float) -> float:
    if not math.isfinite(value) or not 0.0 <= value <= 0.5:
        raise ValueError("lapse_prob must be finite and lie in [0, 0.5]")
    return float(value)


def model_lapse_prob(config: dict[str, Any]) -> float:
    """Read new or historical model metadata, rejecting conflicting aliases."""
    if "epsilon" in config and "lapse_prob" in config and config["epsilon"] != config["lapse_prob"]:
        raise ValueError("epsilon and lapse_prob must agree")
    return validate_lapse_prob(config.get("lapse_prob", config.get("epsilon", NOMINAL_LAPSE_PROB)))


def read_config(path: Path) -> dict[str, Any]:
    with path.open("rb") as stream:
        return tomllib.load(stream)


def configured_seeds(config: dict[str, Any]) -> tuple[int, ...]:
    seeds = tuple(config["experiment"]["seeds"])
    if not seeds or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError("experiment.seeds must contain unsigned 32-bit integers")
    if len(set(seeds)) != len(seeds):
        raise ValueError("experiment.seeds must contain unique values")
    return seeds


def configured_alphas(config: dict[str, Any]) -> tuple[float, ...]:
    alphas = tuple(map(float, config["training"]["sweep"]["alphas"]))
    if len(alphas) < 2 or alphas[0] != 1.0:
        raise ValueError("training.sweep.alphas must start with 1.0 and include a robust alpha")
    if len(set(alphas)) != len(alphas) or any(not 0.0 < alpha <= 1.0 for alpha in alphas):
        raise ValueError("training.sweep.alphas must contain unique values in (0, 1]")
    return alphas


def configured_lapse_probs(config: dict[str, Any]) -> tuple[float, ...]:
    values = tuple(validate_lapse_prob(float(value)) for value in config["evaluation"]["lapse_probs"])
    if not values or values[0] != NOMINAL_LAPSE_PROB:
        raise ValueError("evaluation.lapse_probs must start with 0.01")
    if len(set(values)) != len(values) or any(value < NOMINAL_LAPSE_PROB for value in values):
        raise ValueError("evaluation.lapse_probs must contain unique values >= 0.01")
    return values


def configured_evaluation_seed(config: dict[str, Any]) -> int:
    seed = config["evaluation"]["evaluation_seed"]
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("evaluation.evaluation_seed must be an unsigned 32-bit integer")
    return seed


def validate_role(
    method: str,
    alpha: float,
    outer_exponent: float,
    inner_exponent: float = 1.0,
    lapse_prob: float = NOMINAL_LAPSE_PROB,
) -> None:
    validate_lapse_prob(lapse_prob)
    if method not in ("nominal", "robust", "oracle"):
        raise ValueError("method must be nominal, robust or oracle")
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must lie in (0, 1]")
    if not math.isfinite(outer_exponent) or outer_exponent <= 0.0:
        raise ValueError("outer_exponent must be finite and positive")
    if not math.isfinite(inner_exponent) or inner_exponent <= 0.0:
        raise ValueError("inner_exponent must be finite and positive")
    if method in ("nominal", "robust") and outer_exponent != 1.0:
        raise ValueError("nominal and robust policies require outer_exponent=1")
    if method in ("nominal", "robust") and inner_exponent != 1.0:
        raise ValueError("nominal and robust policies require inner_exponent=1")
    if method in ("nominal", "robust") and lapse_prob != NOMINAL_LAPSE_PROB:
        raise ValueError("nominal and robust policies require lapse_prob=0.01")
    if method in ("nominal", "oracle") and alpha != 1.0:
        raise ValueError("nominal and oracle policies require alpha=1")
    if method == "robust" and alpha == 1.0:
        raise ValueError("alpha=1 is the nominal policy, not a robust training task")


@dataclass(frozen=True)
class TrainingTask:
    seed: int
    method: str
    alpha: float
    outer_exponent: float
    lapse_prob: float = NOMINAL_LAPSE_PROB

    @property
    def policy_directory(self) -> str:
        if self.method == "oracle":
            return f"oracles/lapse-prob/lambda-{self.lapse_prob:g}"
        return f"alpha-{self.alpha:g}"


def training_tasks(config: dict[str, Any], sweep: str) -> tuple[TrainingTask, ...]:
    seeds = configured_seeds(config)
    if sweep == "policies":
        return tuple(
            TrainingTask(seed, "nominal" if alpha == 1.0 else "robust", alpha, 1.0)
            for seed in seeds
            for alpha in configured_alphas(config)
        )
    if sweep == "lapse-oracles":
        return tuple(
            TrainingTask(seed, "oracle", 1.0, 1.0, lapse_prob)
            for seed in seeds
            for lapse_prob in configured_lapse_probs(config)
            if lapse_prob != NOMINAL_LAPSE_PROB
        )
    raise ValueError("sweep must be policies or lapse-oracles")


def task_at_index(config: dict[str, Any], sweep: str, index: int) -> TrainingTask:
    tasks = training_tasks(config, sweep)
    if not 0 <= index < len(tasks):
        raise ValueError(f"{sweep} array task {index} is outside 0-{len(tasks) - 1}")
    return tasks[index]


MODEL_CONVENTIONS = {
    "model": "htd",
    "obs_dim": 1,
    "design_dim": 2,
    "param_dim": 2,
    "design_scale": 6.0,
    "delayed_reward": 100.0,
    "choice_noise_offset": 0.001,
    "observation_convention": "one_is_immediate",
    "tokenizer": "pair",
}

ENTROPY_SCHEDULE_DEFAULTS = {
    "entropy_final_mult": 0.01,
    "entropy_hold_epochs": 250,
    "entropy_decay_epochs": 1000,
}

EXPONENTIAL_ENTROPY_DEFAULTS = {
    "entropy_final_mult": 0.01,
    "entropy_hold_epochs": 0,
    "entropy_decay_epochs": 2500,
}


def build_entropy_schedule(config: RSACConfig):
    """Build an optional schedule from serializable checkpoint settings."""
    kind = config.entropy.get("entropy_schedule", "constant")
    if kind == "constant":
        return None
    if kind not in ("cosine", "exponential"):
        raise ValueError("entropy_schedule must be constant, cosine, or exponential")
    if config.entropy["entropy_learning_rate"] or config.entropy["entropy_decay_rate"]:
        raise ValueError(f"{kind} entropy scheduling requires entropy_learning_rate=0 and entropy_decay_rate=0")
    if kind == "exponential":
        if config.entropy.get("entropy_hold_epochs", 0) != 0:
            raise ValueError("exponential entropy scheduling requires entropy_hold_epochs=0")
        return exponential_entropy_schedule(
            init_value=config.entropy["entropy_init_mult"],
            final_value=config.entropy["entropy_final_mult"],
            decay_epochs=config.entropy["entropy_decay_epochs"],
        )
    return cosine_entropy_schedule(
        init_value=config.entropy["entropy_init_mult"],
        final_value=config.entropy["entropy_final_mult"],
        hold_epochs=config.entropy["entropy_hold_epochs"],
        decay_epochs=config.entropy["entropy_decay_epochs"],
    )


def load_config(path: Path) -> RSACConfig:
    """Read named experiment and training sections for a single RSAC task."""
    source = read_toml(path)
    if "finetuning" in source:
        raise ValueError("use the finetune entry point with a source checkpoint")
    config = rsac_config(source)
    config.run["objective"] = information_objective(source["experiment"])
    return config


def create_model(
    config: RSACConfig,
    *,
    outer_exponent: float = 1.0,
    inner_exponent: float | None = None,
    lapse_prob: float | None = None,
):
    """Build a simulation/scoring SSM without a training filter."""
    if inner_exponent is None:
        inner_exponent = float(config.model["inner_exponent"])
    if not math.isfinite(config.prior["k_loc"]):
        raise ValueError("k_loc must be finite")
    for field in ("k_scale", "choice_noise_scale"):
        if not math.isfinite(config.prior[field]) or config.prior[field] <= 0:
            raise ValueError(f"{field} must be finite and positive")
    if lapse_prob is None:
        lapse_prob = model_lapse_prob(config.model)
    prior = HTDPrior(config.prior["k_loc"], config.prior["k_scale"], config.prior["choice_noise_scale"])
    return create_htd_ssm(
        prior=prior,
        lapse_prob=lapse_prob,
        log_k_mean=prior.log_k_mean,
        inner_exponent=inner_exponent,
        outer_exponent=outer_exponent,
    )


def resolve_training_config(
    path: Path,
    *,
    method: str,
    alpha: float,
    outer_exponent: float,
    seed: int | None,
    entropy_options: dict[str, Any] | None = None,
    inner_exponent: float | None = None,
    num_time_steps: int | None = None,
    lapse_prob: float | None = None,
) -> RSACConfig:
    """Resolve one task without flattening the scientific configuration."""
    config = load_config(path)
    configured_seeds(read_toml(path))
    configured_alphas(read_toml(path))
    effective_lapse = model_lapse_prob(config.model) if lapse_prob is None else validate_lapse_prob(lapse_prob)
    config.model.update(
        epsilon=effective_lapse,
        lapse_prob=effective_lapse,
        training_lapse_prob=effective_lapse,
        evaluation_lapse_prob=effective_lapse,
    )
    if inner_exponent is not None:
        config.model["inner_exponent"] = inner_exponent
    if num_time_steps is not None:
        config.simulation["num_time_steps"] = num_time_steps
    if type(config.simulation["num_time_steps"]) is not int or config.simulation["num_time_steps"] <= 0:
        raise ValueError("num_time_steps must be a positive integer")
    if entropy_options:
        allowed = {"entropy_schedule", "entropy_init_mult", *ENTROPY_SCHEDULE_DEFAULTS}
        if unexpected := entropy_options.keys() - allowed:
            raise ValueError(f"unsupported entropy options: {sorted(unexpected)}")
        config.entropy.update(entropy_options)
    kind = config.entropy.get("entropy_schedule", "constant")
    if kind in ("cosine", "exponential"):
        defaults = EXPONENTIAL_ENTROPY_DEFAULTS if kind == "exponential" else ENTROPY_SCHEDULE_DEFAULTS
        for name, default in defaults.items():
            config.entropy.setdefault(name, default)
    build_entropy_schedule(config)
    if seed is None:
        if len(config.experiment["seeds"]) != 1:
            raise ValueError("--seed is required when multiple seeds are configured")
        seed = config.experiment["seeds"][0]
    if seed not in config.experiment["seeds"]:
        raise ValueError(f"seed {seed} is not configured")
    validate_role(method, alpha, outer_exponent, config.model["inner_exponent"], effective_lapse)
    config.model["outer_exponent"] = outer_exponent
    config.run.update(
        method=method,
        alpha=alpha,
        seed=seed,
        config_path=str(path.resolve()),
        config_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        **MODEL_CONVENTIONS,
    )
    model = create_model(config, outer_exponent=outer_exponent)
    config.run["log_k_mean"] = model.likelihood.log_k_mean
    return config


def create_env(config: RSACConfig, *, evaluation: bool = False):
    """Create a nominal or oracle IBIS BA-MDP with a log-space move kernel."""
    validate_role(
        config.run["method"],
        config.run["alpha"],
        config.model["outer_exponent"],
        config.model["inner_exponent"],
        model_lapse_prob(config.model),
    )
    model = create_model(config, outer_exponent=config.model["outer_exponent"])
    arguments: dict[str, Any] = dict(
        kernel=create_log_random_walk_kernel(
            proposal_fn=make_cov_proposal(scale=config.ibis["rwmh_scale"]), num_moves=config.ibis["num_kernel_moves"]
        ),
        num_particles=(
            config.callback.get("num_eval_belief_particles", config.ibis["num_belief_particles"])
            if evaluation
            else config.ibis["num_belief_particles"]
        ),
        ess_threshold=config.ibis["belief_ess_threshold"],
        prior=model.prior,
        lapse_prob=model.likelihood.lapse_prob,
        log_k_mean=model.likelihood.log_k_mean,
    )
    if config.run["method"] == "oracle":
        return create_htd_exponent_bamdp(
            **arguments, inner_exponent=config.model["inner_exponent"], outer_exponent=config.model["outer_exponent"]
        ).with_objective(config.run.get("objective", "sibson"))
    return create_htd_bamdp(**arguments).with_objective(config.run.get("objective", "sibson"))


def build_policy(config: RSACConfig, model, *, rngs=None):
    """Build the deployment policy without critics or training state."""
    if rngs is None:
        rngs = nnx.Rngs(config.run["seed"])
    return pooling_policy(policy_settings(config.policy, prefix="policy_"), model, tokenizer="pair", rngs=rngs)


def checkpoint_lapse_metadata(config: dict[str, Any]) -> dict[str, Any]:
    """Normalize historical metadata in memory; never rewrite saved provenance."""
    values = dict(config)
    lapse_prob = model_lapse_prob(values)
    for field in ("training_lapse_prob", "evaluation_lapse_prob"):
        if field in values and values[field] != lapse_prob:
            raise ValueError(f"checkpoint {field} disagrees with its training likelihood")
        values[field] = lapse_prob
    values.update(epsilon=lapse_prob, lapse_prob=lapse_prob)
    return values


@dataclass(frozen=True)
class LapseDgpSpec:
    index: int
    lapse_prob: float
    outer_exponent: float = 1.0
    inner_exponent: float = 1.0

    @property
    def is_nominal(self) -> bool:
        return self.lapse_prob == 0.01

    @property
    def axis(self) -> str:
        return "lapse_prob"

    @property
    def name(self) -> str:
        return f"lapse-prob-lambda-{self.lapse_prob:g}"


@dataclass(frozen=True)
class SavedPolicySpec:
    policy_id: str
    alpha: float
    role: str
    run_dir: Path
    outer_exponent: float = 1.0
    inner_exponent: float = 1.0
    lapse_prob: float | None = None


def lapse_dgp_specs(config: dict[str, Any], *, selected_lapse_probs: tuple[float, ...] | None = None):
    configured = configured_lapse_probs(config)
    selected = configured if selected_lapse_probs is None else selected_lapse_probs
    if not selected:
        raise ValueError("at least one lapse probability must be selected")
    indices = []
    for value in selected:
        matches = [index for index, lapse in enumerate(configured) if np.isclose(lapse, value, rtol=0, atol=1e-12)]
        if len(matches) != 1:
            raise ValueError(f"lapse probability {value:g} is not uniquely configured")
        indices.append(matches[0])
    if len(set(indices)) != len(indices):
        raise ValueError("selected lapse probabilities must be unique")
    return tuple(LapseDgpSpec(index, configured[index]) for index in indices)


def policy_specs(*, checkpoint_root: Path, seed: int, alphas: tuple[float, ...], dgp: LapseDgpSpec):
    root = checkpoint_root / "seeds" / f"seed-{seed}" / "policies"
    specs = [
        SavedPolicySpec(
            f"alpha-{alpha:g}",
            alpha,
            "nominal" if alpha == 1.0 else "robust",
            checkpoint_directory(checkpoint_root, seed, f"alpha-{alpha:g}"),
            lapse_prob=0.01,
        )
        for alpha in alphas
    ]
    if not dgp.is_nominal:
        oracle_dir = checkpoint_directory(
            checkpoint_root,
            seed,
            f"oracle-lapse-{dgp.lapse_prob:g}",
            legacy_id=f"oracles/lapse-prob/lambda-{dgp.lapse_prob:g}",
        )
        specs.append(
            SavedPolicySpec(
                "oracle",
                1.0,
                "oracle",
                oracle_dir,
                dgp.outer_exponent,
                dgp.inner_exponent,
                dgp.lapse_prob,
            )
        )
    return tuple(specs)


def load_policy(spec: SavedPolicySpec, *, seed: int, model_config: RSACConfig):
    """Validate model/horizon provenance and load only the saved policy."""
    if not all((spec.run_dir / name).is_file() for name in ("policy.pkl", "results.json", "_SUCCESS")):
        raise FileNotFoundError(f"incomplete policy checkpoint: {spec.run_dir}")
    result = json.loads((spec.run_dir / "results.json").read_text())
    if result.get("schema_version") != 1:
        raise ValueError(f"unsupported HTD checkpoint schema in {spec.run_dir}")
    config = checkpoint_lapse_metadata(result["config"])
    model = create_model(
        model_config,
        outer_exponent=spec.outer_exponent,
        inner_exponent=spec.inner_exponent,
        lapse_prob=spec.lapse_prob,
    )
    expected = {
        **MODEL_CONVENTIONS,
        "seed": seed,
        "alpha": spec.alpha,
        "method": spec.role,
        "outer_exponent": spec.outer_exponent,
        "inner_exponent": spec.inner_exponent,
        "epsilon": model.likelihood.epsilon,
        "training_lapse_prob": model.likelihood.lapse_prob,
        "log_k_mean": model.likelihood.log_k_mean,
        "k_loc": model.prior.k_loc,
        "k_scale": model.prior.k_scale,
        "choice_noise_scale": model.prior.choice_noise_scale,
        "num_time_steps": model_config.simulation["num_time_steps"],
    }
    mismatches = {}
    for name, value in expected.items():
        recorded = config.get(name)
        if isinstance(value, float):
            matches = isinstance(recorded, (int, float)) and np.isclose(recorded, value, rtol=0, atol=1e-12)
        else:
            matches = recorded == value
        if not matches:
            mismatches[name] = {"expected": value, "recorded": recorded}
    if mismatches:
        raise ValueError(f"checkpoint mismatch in {spec.run_dir}: {mismatches}")
    policy = build_policy(checkpoint_config(config), model)
    verify_checksums(spec.run_dir)
    load_module_state(spec.run_dir / "policy.pkl", policy)
    return policy


def planned_tasks(*, config_path: Path | None, campaign: Path, kind: str, source_root: Path | None = None):
    """Enumerate fresh or explicitly initialized HTD branches."""
    from experiments.shared.artifacts import checkpoint_directory
    from experiments.shared.tasks import training_task

    tasks = []
    if kind == "finetune":
        from experiments.studies.htd_lapse_misspecification.finetune import (
            finetuning_tasks,
        )

        if source_root is None:
            raise ValueError("fine-tuning requires --source-root")
        path = config_path or Path(__file__).with_name("finetune.toml")
        for index, task in enumerate(finetuning_tasks(read_config(path))):
            checkpoint = checkpoint_directory(source_root, task.seed, "alpha-1")
            tasks.append(
                training_task(
                    study="htd_lapse_misspecification",
                    config=path,
                    campaign=campaign,
                    seed=task.seed,
                    role=task.method,
                    alpha=task.alpha,
                    policy_id=(
                        f"oracle-lapse-{task.lapse_prob:g}" if task.method == "oracle" else f"alpha-{task.alpha:g}"
                    ),
                    scenario=f"lapse {task.lapse_prob:g}",
                    initialization=f"policy weights: {checkpoint}; fresh training state; one std reset",
                    entrypoint="finetune",
                    arguments=["--checkpoint-dir", str(checkpoint), "--task-index", str(index)],
                )
            )
        return tuple(tasks)
    if source_root is not None:
        raise ValueError("--source-root applies only to fine-tuning")
    for group, sweep in (("policies", "policies"), ("oracles", "lapse-oracles")):
        if kind not in ("all", group):
            continue
        path = config_path or Path(__file__).with_name("policies.toml" if group == "policies" else "config.toml")
        for task in training_tasks(read_config(path), sweep):
            policy_id = f"oracle-lapse-{task.lapse_prob:g}" if task.method == "oracle" else f"alpha-{task.alpha:g}"
            tasks.append(
                training_task(
                    study="htd_lapse_misspecification",
                    config=path,
                    campaign=campaign,
                    seed=task.seed,
                    role=task.method,
                    alpha=task.alpha,
                    policy_id=policy_id,
                    scenario=f"lapse {task.lapse_prob:g}",
                    arguments=[
                        "--seed",
                        str(task.seed),
                        "--method",
                        task.method,
                        "--alpha",
                        str(task.alpha),
                        "--outer-exponent",
                        str(task.outer_exponent),
                        "--lapse-prob",
                        str(task.lapse_prob),
                    ],
                )
            )
    return tuple(tasks)
