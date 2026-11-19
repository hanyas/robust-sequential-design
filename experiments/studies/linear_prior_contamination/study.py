"""Models, scenarios and checkpoint loading for prior contamination."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax.numpy as jnp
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
from robayesed.bamdp.schedules import validate_update_schedule
from robayesed.envs import BAMDP
from robayesed.envs import GaussianMixturePrior
from robayesed.envs import create_linear_bamdp
from robayesed.envs import create_linear_mixture_bamdp
from robayesed.envs import create_linear_ssm
from robayesed.inference import create_random_walk_kernel
from robayesed.inference import make_cov_proposal
from robayesed.policy import GaussPoolingPolicy
from robayesed.utils import load_module_state

DEFAULT_PRIOR_MEAN = (14.7, 0.0, 3.0)
DEFAULT_PRIOR_STD = (0.1**0.5,) * 3

PriorStd = float | tuple[float, float, float]


def normalize_prior_std(values: float | Sequence[float]) -> PriorStd:
    """Normalize one shared or three marginal prior standard deviations."""
    if isinstance(values, (float, int)):
        normalized = (float(values),)
    else:
        normalized = tuple(map(float, values))
    if len(normalized) not in (1, 3):
        raise ValueError("prior_std must contain either one shared or three marginal values")
    if any(not math.isfinite(value) or value <= 0.0 for value in normalized):
        raise ValueError("prior_std values must be finite and positive")
    if len(normalized) == 1:
        return float(normalized[0])
    return (normalized[0], normalized[1], normalized[2])


def prior_std_vector(prior_std: PriorStd) -> tuple[float, float, float]:
    """Return three marginal standard deviations for logging and labels."""
    if not isinstance(prior_std, tuple):
        value = float(prior_std)
        return (value, value, value)
    return (prior_std[0], prior_std[1], prior_std[2])


def load_config(path: Path) -> RSACConfig:
    """Bind the study recipe to the existing actor-critic training settings."""
    source = read_config(path)
    experiment = source["experiment"]
    training = source["training"]
    inference = source["inference"]
    entropy = source["entropy"]
    if entropy["mode"] not in ("learned", "constant"):
        raise ValueError("entropy.mode must be 'learned' or 'constant'")
    if entropy["mode"] == "learned" and entropy["learning_rate"] <= 0:
        raise ValueError("learned entropy requires a positive entropy.learning_rate")
    if entropy["mode"] == "constant" and (entropy["learning_rate"] != 0 or entropy["decay_rate"] != 0):
        raise ValueError("constant entropy requires learning_rate=0 and decay_rate=0")
    replay_names = {"max_buffer_size", "min_buffer_size", "num_design_samples"}
    config = rsac_config(
        {
            "experiment": {name: experiment[name] for name in ("objective", "seeds", "output_root")},
            "training": {
                "sweep": {"alphas": experiment["alphas"]},
                "prior": {"mean": source["model"]["prior_mean"], "std": source["model"]["prior_std"]},
                "simulation": {
                    "num_time_steps": experiment["num_time_steps"],
                    "num_sim_envs": training["num_sim_envs"],
                },
                "optimization": {
                    name: value for name, value in training.items() if name not in replay_names | {"num_sim_envs"}
                },
                "replay": {name: training[name] for name in replay_names},
                "ibis": {
                    "num_belief_particles": inference["num_particles"],
                    "belief_ess_threshold": inference["ess_threshold"],
                    "num_kernel_moves": inference["num_mcmc_moves"],
                    "rwmh_scale": inference["rwmh_scale"],
                },
                "entropy": {
                    "entropy_init_mult": entropy["init_value"],
                    "entropy_learning_rate": entropy["learning_rate"],
                    "entropy_decay_rate": entropy["decay_rate"],
                },
                "policy": {f"policy_{name}": value for name, value in source["policy"].items()},
                "critic": {f"critic_{name}": value for name, value in source["critic"].items()},
                "callback": source["callback"],
                "logging": source["logging"],
            },
        }
    )
    config.run["objective"] = information_objective(source["experiment"])
    config.run["inference_method"] = inference["method"]
    config.optimization.setdefault("num_critic_warmup_epochs", 0)
    config.optimization.setdefault("policy_update_interval", 1)
    return config


def create_env(
    prior_std: PriorStd = DEFAULT_PRIOR_STD,
    prior_mean: tuple[float, float, float] = DEFAULT_PRIOR_MEAN,
    *,
    contamination_weight: float | None = None,
    contamination_mean: tuple[float, float, float] | None = None,
    contamination_std: PriorStd | None = None,
    num_belief_particles: int = 256,
    belief_ess_threshold: float = 0.75,
    num_kernel_moves: int = 3,
    rwmh_scale: float = 1.25,
) -> BAMDP[Any]:
    """Build an IBIS BA-MDP with the nominal or contaminated prior."""
    kernel = create_random_walk_kernel(
        proposal_fn=make_cov_proposal(scale=rwmh_scale),
        num_moves=num_kernel_moves,
    )
    prior_contamination_requested = any(
        value is not None for value in (contamination_weight, contamination_mean, contamination_std)
    )
    if contamination_weight is not None:
        if contamination_mean is None or contamination_std is None:
            raise ValueError("contamination_mean and contamination_std are required for a mixture prior")
        return create_linear_mixture_bamdp(
            kernel=kernel,
            contamination_weight=contamination_weight,
            num_particles=num_belief_particles,
            ess_threshold=belief_ess_threshold,
            prior_std=jnp.asarray(prior_std),
            prior_mean=jnp.asarray(prior_mean),
            contamination_std=jnp.asarray(contamination_std),
            contamination_mean=jnp.asarray(contamination_mean),
        )
    if prior_contamination_requested:
        raise ValueError("contamination_weight is required with contamination_mean and contamination_std")
    return create_linear_bamdp(
        kernel=kernel,
        num_particles=num_belief_particles,
        ess_threshold=belief_ess_threshold,
        prior_std=jnp.asarray(prior_std),
        prior_mean=jnp.asarray(prior_mean),
    )


@dataclass(frozen=True)
class MixtureDgpSpec:
    """One configured prior-mixture DGP."""

    index: int
    weight: float
    contamination_kind: str
    nominal_mean: tuple[float, float, float]
    nominal_std: tuple[float, float, float]
    contamination_mean: tuple[float, float, float]
    contamination_std: tuple[float, float, float]
    mixture_assignment: str

    @property
    def name(self) -> str:
        return f"mixture-s-{self.weight:g}"


@dataclass(frozen=True)
class SavedPolicySpec:
    """A saved nominal, robust, or mixture-oracle policy."""

    policy_id: str
    alpha: float
    role: str
    run_dir: Path


def read_config(path: Path) -> dict[str, Any]:
    """Read the scientific setup and execution settings without flattening them."""
    config = read_toml(path)
    if config["inference"]["method"] != "ibis":
        raise ValueError("linear prior-contamination training requires inference.method='ibis'")
    training = config["training"]
    validate_update_schedule(
        training["num_learning_epochs"],
        training.get("num_critic_warmup_epochs", 0),
        training.get("policy_update_interval", 1),
    )
    configured_alphas(config)
    mixture_dgp_specs(config)
    return config


def _float_triple(values: Any, *, name: str) -> tuple[float, float, float]:
    output = tuple(map(float, values))
    if len(output) != 3 or not all(np.isfinite(output)):
        raise ValueError(f"{name} must contain exactly three finite values")
    return output[0], output[1], output[2]


def configured_alphas(config: dict[str, Any]) -> tuple[float, ...]:
    """Return the nominal alpha followed by the robust alphas."""
    alphas = tuple(map(float, config["experiment"]["alphas"]))
    if len(alphas) < 2 or alphas[0] != 1.0:
        raise ValueError("experiment.alphas must start with 1.0 and include a robust alpha")
    if len(set(alphas)) != len(alphas) or any(not 0.0 < alpha <= 1.0 for alpha in alphas):
        raise ValueError("experiment.alphas must contain unique values in (0, 1]")
    return alphas


def configured_evaluation_seed(config: dict[str, Any]) -> int:
    """Return the evaluation RNG seed, independent of policy training seeds."""
    value = config["evaluation"].get("seed")
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("evaluation.seed must be an integer")
    if not 0 <= value <= np.iinfo(np.uint32).max:
        raise ValueError("evaluation.seed must lie in [0, 2**32 - 1]")
    return value


def mixture_dgp_specs(
    config: dict[str, Any],
    *,
    selected_weights: tuple[float, ...] | None = None,
) -> tuple[MixtureDgpSpec, ...]:
    """Build truth scenarios using the model prior as the dominant component."""
    nominal = config["model"]
    truth = config["truth"]
    configured_weights = tuple(map(float, truth["mixture_weights"]))
    if not configured_weights or len(set(configured_weights)) != len(configured_weights):
        raise ValueError("truth.mixture_weights must contain unique values")
    if any(not 0.0 <= weight < 1.0 for weight in configured_weights):
        raise ValueError("truth.mixture_weights must lie in [0, 1)")

    weights = configured_weights if selected_weights is None else selected_weights
    if not weights or len(set(weights)) != len(weights):
        raise ValueError("selected mixture weights must be nonempty and unique")
    matched_weights = []
    for weight in weights:
        matches = [configured for configured in configured_weights if np.isclose(weight, configured)]
        if not matches:
            raise ValueError(f"mixture weight {weight:g} is not configured")
        matched_weights.append(matches[0])
    if len(set(matched_weights)) != len(matched_weights):
        raise ValueError("selected mixture weights must resolve to distinct configured values")

    nominal_mean = _float_triple(nominal["prior_mean"], name="model.prior_mean")
    nominal_std = prior_std_vector(normalize_prior_std(nominal["prior_std"]))
    contamination_mean = _float_triple(
        truth["contamination_mean"],
        name="truth.contamination_mean",
    )
    contamination_std = prior_std_vector(normalize_prior_std(truth["contamination_std"]))
    mixture_assignment = "one_parameter_component_per_trajectory"

    return tuple(
        MixtureDgpSpec(
            index=configured_weights.index(weight),
            weight=weight,
            contamination_kind="prior",
            nominal_mean=nominal_mean,
            nominal_std=nominal_std,
            contamination_mean=contamination_mean,
            contamination_std=contamination_std,
            mixture_assignment=mixture_assignment,
        )
        for weight in matched_weights
    )


def create_dgp_model(dgp: MixtureDgpSpec):
    nominal = create_linear_ssm(
        prior_mean=jnp.asarray(dgp.nominal_mean),
        prior_std=jnp.asarray(dgp.nominal_std),
    )
    if dgp.weight == 0.0:
        return nominal
    contaminant = create_linear_ssm(
        prior_mean=jnp.asarray(dgp.contamination_mean),
        prior_std=jnp.asarray(dgp.contamination_std),
    )
    mixture = GaussianMixturePrior(
        log_weights=jnp.log(jnp.asarray([1.0 - dgp.weight, dgp.weight])),
        means=jnp.stack([nominal.prior.mean, contaminant.prior.mean]),
        covs=jnp.stack([nominal.prior.cov, contaminant.prior.cov]),
    )
    return nominal._replace(prior=mixture)


def policy_specs(
    *,
    checkpoint_root: Path,
    seed: int,
    alphas: tuple[float, ...],
    dgp: MixtureDgpSpec,
) -> tuple[SavedPolicySpec, ...]:
    policy_root = checkpoint_root / "seeds" / f"seed-{seed}" / "policies"
    specs = [
        SavedPolicySpec(
            policy_id=f"alpha-{alpha:g}",
            alpha=alpha,
            role="nominal" if alpha == 1.0 else "robust",
            run_dir=checkpoint_directory(checkpoint_root, seed, f"alpha-{alpha:g}"),
        )
        for alpha in alphas
    ]
    if dgp.weight > 0.0:
        oracle_directory = policy_root / "oracles" / "prior-mixture" / f"s-{dgp.weight:g}"
        specs.append(
            SavedPolicySpec(
                policy_id="oracle",
                alpha=1.0,
                role="oracle",
                run_dir=checkpoint_directory(
                    checkpoint_root,
                    seed,
                    f"oracle-mixture-{dgp.weight:g}",
                    legacy_id=f"oracles/prior-mixture/s-{dgp.weight:g}",
                ),
            )
        )
    return tuple(specs)


def load_policy(
    spec: SavedPolicySpec,
    *,
    seed: int,
    dgp: MixtureDgpSpec,
) -> GaussPoolingPolicy:
    """Validate and reconstruct a policy without recreating its training filter."""
    result_path = spec.run_dir / "results.json"
    policy_path = spec.run_dir / "policy.pkl"
    if not (spec.run_dir / "_SUCCESS").is_file() or not result_path.is_file() or not policy_path.is_file():
        raise FileNotFoundError(f"incomplete policy checkpoint: {spec.run_dir}")
    config = json.loads(result_path.read_text())["config"]
    expected = {
        "seed": seed,
        "alpha": spec.alpha,
        "method": spec.role,
        "training_prior_mean": list(dgp.nominal_mean),
        "training_prior_std": list(dgp.nominal_std),
    }
    if spec.role == "oracle":
        expected.update(
            contamination_weight=dgp.weight,
            contamination_mean=list(dgp.contamination_mean),
            contamination_std=list(dgp.contamination_std),
        )
    mismatches = {}
    for name, value in expected.items():
        recorded = config.get(name)
        if isinstance(value, list):
            matches = recorded is not None and np.allclose(recorded, value, rtol=0.0, atol=1e-12)
        elif isinstance(value, float):
            matches = recorded is not None and np.isclose(float(recorded), value, rtol=0.0, atol=1e-12)
        else:
            matches = recorded == value
        if not matches:
            mismatches[name] = {"expected": value, "recorded": recorded}
    if mismatches:
        raise ValueError(f"checkpoint mismatch in {result_path}: {mismatches}")

    model = create_linear_ssm(
        prior_mean=jnp.asarray(dgp.nominal_mean),
        prior_std=jnp.asarray(dgp.nominal_std),
    )
    policy = build_policy(checkpoint_config(config), model)
    verify_checksums(spec.run_dir)
    load_module_state(policy_path, policy)
    return policy


def build_policy(config: RSACConfig, model, *, rngs=None):
    """Build the deployment policy without critics or training state."""
    if rngs is None:
        rngs = nnx.Rngs(config.run["seed"])
    return pooling_policy(policy_settings(config.policy, prefix="policy_"), model, tokenizer="transition", rngs=rngs)


def planned_tasks(*, config_path: Path | None, campaign: Path, kind: str, source_root: Path | None = None):
    """Enumerate nominal, robust and positive-contamination oracle tasks."""
    from experiments.shared.tasks import training_task

    if kind == "finetune" or source_root is not None:
        raise ValueError("this study trains fresh policies")
    path = config_path or Path(__file__).with_name("config.toml")
    source = read_config(path)
    tasks = []
    for role_group in ("policies", "oracles"):
        if kind not in ("all", role_group):
            continue
        for seed in source["experiment"]["seeds"]:
            if role_group == "policies":
                for alpha in configured_alphas(source):
                    role = "nominal" if alpha == 1 else "robust"
                    tasks.append(
                        training_task(
                            study="linear_prior_contamination",
                            config=path,
                            campaign=campaign,
                            seed=seed,
                            role=role,
                            alpha=alpha,
                            policy_id=f"alpha-{alpha:g}",
                            scenario="nominal prior",
                            arguments=[
                                "--seed",
                                str(seed),
                                "--method",
                                role,
                                "--alpha",
                                str(alpha),
                                "--prior-mean",
                                *map(str, source["model"]["prior_mean"]),
                                "--prior-std",
                                *map(str, source["model"]["prior_std"]),
                            ],
                        )
                    )
            else:
                for dgp in mixture_dgp_specs(source):
                    if dgp.weight == 0:
                        continue
                    tasks.append(
                        training_task(
                            study="linear_prior_contamination",
                            config=path,
                            campaign=campaign,
                            seed=seed,
                            role="oracle",
                            alpha=1.0,
                            policy_id=f"oracle-mixture-{dgp.weight:g}",
                            scenario=f"prior mixture {dgp.weight:g}",
                            arguments=[
                                "--seed",
                                str(seed),
                                "--method",
                                "oracle",
                                "--alpha",
                                "1",
                                "--prior-mean",
                                *map(str, dgp.nominal_mean),
                                "--prior-std",
                                *map(str, dgp.nominal_std),
                                "--contamination-weight",
                                str(dgp.weight),
                                "--contamination-mean",
                                *map(str, dgp.contamination_mean),
                                "--contamination-std",
                                *map(str, dgp.contamination_std),
                            ],
                        )
                    )
    return tuple(tasks)
