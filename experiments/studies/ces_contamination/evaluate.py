"""Save matched CES contamination trajectories and deployment scores."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import random

from experiments.shared.artifacts import checkpoint_directory
from experiments.shared.artifacts import mark_complete
from experiments.shared.artifacts import write_json
from experiments.shared.artifacts import write_run_manifest
from experiments.shared.sampling import scenario_keys
from experiments.shared.statistics import paired_mean_summary
from experiments.studies.ces_contamination.study import DEFAULT_CONFIG
from experiments.studies.ces_contamination.study import configured_policy_specs
from experiments.studies.ces_contamination.study import create_model
from experiments.studies.ces_contamination.study import load_policy
from experiments.studies.ces_contamination.study import read_config
from robayesed.evaluation import estimate_pointwise_spce_from_trajectories
from robayesed.evaluation import simulate_trajectories

SCHEMA_VERSION = 1


def evaluate_policy(
    true_model,
    policy,
    rollout_key,
    contrasts,
    *,
    num_trajectories,
    horizon,
    trajectory_batch_size=64,
    parameter_batch_size=256,
    stochastic=False,
):
    """Roll out a policy under the true model and score each trajectory by true-model sPCE.

    Args:
        true_model
            Deployment model providing the prior and likelihood.
        policy
            Policy to deploy.
        rollout_key
            Random key shared by all policies.
        contrasts
            Contrast parameters drawn from the true prior, shared by all policies.
        num_trajectories
            Number of trajectories.
        horizon
            Number of designs per trajectory.
        trajectory_batch_size
            Trajectories per sPCE batch.
        parameter_batch_size
            Contrast parameters per sPCE batch.
        stochastic
            Sample designs instead of using the policy mean.

    Returns:
        tuple[Trajectories, Array]
            Simulated trajectories and their per-trajectory sPCE.
    """
    trajectory = simulate_trajectories(
        rollout_key,
        true_model.prior,
        true_model.likelihood,
        policy,
        num_trajectories=num_trajectories,
        num_time_steps=horizon,
        stochastic=stochastic,
    )
    utilities = estimate_pointwise_spce_from_trajectories(
        true_model.likelihood,
        trajectory.parameters,
        trajectory.observations,
        trajectory.designs,
        contrasts,
        trajectory_batch_size=trajectory_batch_size,
        parameter_batch_size=parameter_batch_size,
    )
    if not bool(jnp.all(jnp.isfinite(utilities))):
        raise FloatingPointError("non-finite true-likelihood sPCE")
    return trajectory, utilities


def trajectory_diagnostics(true_model, trajectory, utilities, num_spce_samples):
    """Summarize basket distances, censored ratings and sPCE saturation.

    Args:
        true_model
            Deployment model.
        trajectory
            Simulated trajectories.
        utilities
            Per-trajectory sPCE.
        num_spce_samples
            Number of sPCE terms, whose logarithm bounds the score.

    Returns:
        tuple[dict, dict]
            Summary statistics, and per-trajectory diagnostic arrays.
    """
    likelihood = true_model.likelihood
    physical = likelihood._base()._bijector().forward(trajectory.designs)
    ratings = np.asarray(trajectory.observations[:, 1:, 0])
    utilities = np.asarray(utilities)
    distances = np.asarray(jnp.linalg.norm(physical[..., :3] - physical[..., 3:], axis=-1))
    diagnostics = {
        "basket_distance_mean_by_stage": distances.mean(axis=0).tolist(),
        "rating_censored_fraction_by_stage": ((ratings <= likelihood.epsilon) | (ratings >= 1 - likelihood.epsilon))
        .mean(axis=0)
        .tolist(),
        "spce_ceiling": float(np.log(num_spce_samples)),
        "spce_fraction_within_005_of_ceiling": float(np.mean(utilities >= np.log(num_spce_samples) - 0.05)),
    }
    return diagnostics, {
        "physical_designs": np.asarray(physical),
        "basket_distances": distances,
    }


def _sha256(path: Path) -> str:
    """Hash a file in 1 MiB blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def evaluate(
    config: dict,
    checkpoint_root: Path,
    output_dir: Path,
    *,
    evaluation_seed: int | None = None,
    split: str = "exploratory",
    policy_ids: list[str] | tuple[str, ...] | None = None,
    checkpoint_dirs: dict[str, Path] | None = None,
) -> Path:
    """Evaluate selected saved full-budget policies on one evaluation bank.

    A ``fresh`` split requires an explicit seed distinct from the configured exploratory seed.

    Args:
        config: dict
            Study configuration with an ``evaluation`` section.
        checkpoint_root: Path
            Campaign root holding the checkpoints.
        output_dir: Path
            New evaluation directory.
        evaluation_seed: int | None
            Evaluation bank seed, defaulting to the configured one.
        split: str
            ``exploratory`` or ``fresh``.
        policy_ids: list[str] | tuple[str, ...] | None
            Policies to evaluate, including ``nominal``; all configured policies by default.
        checkpoint_dirs: dict[str, Path] | None
            Checkpoint directory overrides keyed by policy identifier.

    Returns:
        Path
            The completed evaluation directory.
    """
    from experiments.studies.ces_contamination.study import configured_policy_specs
    from experiments.studies.ces_contamination.study import create_model
    from experiments.studies.ces_contamination.study import load_policy

    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"evaluation output already exists: {output_dir}")
    settings = config["evaluation"]
    # With epsilon=2**-22, float32 sigmoid quantization shifts the effective
    # upper censoring threshold. Float64 deployment avoids that scoring artifact.
    if type(settings.get("enable_x64", True)) is not bool:
        raise ValueError("evaluation.enable_x64 must be boolean")
    jax.config.update("jax_enable_x64", settings.get("enable_x64", True))
    jax.config.update("jax_default_matmul_precision", "highest")
    configured_seed = settings["evaluation_seed"]
    seed = configured_seed if evaluation_seed is None else evaluation_seed
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("evaluation seed must be an unsigned 32-bit integer")
    if split not in ("exploratory", "fresh"):
        raise ValueError("split must be exploratory or fresh")
    if split == "fresh" and (evaluation_seed is None or seed == configured_seed):
        raise ValueError("fresh evaluation requires an explicit seed distinct from the exploratory seed")
    for name, minimum in (
        ("num_trajectories", 2),
        ("num_spce_samples", 2),
        ("trajectory_batch_size", 1),
        ("parameter_batch_size", 1),
        ("bootstrap_draws", 2),
    ):
        value = settings.get(name, 2000) if name == "bootstrap_draws" else settings[name]
        if type(value) is not int or value < minimum:
            raise ValueError(f"evaluation.{name} must be an integer >= {minimum}")
    if type(settings.get("stochastic", False)) is not bool:
        raise ValueError("evaluation.stochastic must be boolean")
    specs = configured_policy_specs(config)
    available = {spec.policy_id: spec for spec in specs}
    selected = list(available) if policy_ids is None else list(policy_ids)
    if len(set(selected)) != len(selected) or "nominal" not in selected:
        raise ValueError("selected policies must be unique and include nominal")
    unknown = set(selected).difference(available)
    if unknown:
        raise ValueError(f"unconfigured policy IDs: {sorted(unknown)}")
    specs = [available[policy_id] for policy_id in selected]
    checkpoint_dirs = {} if checkpoint_dirs is None else checkpoint_dirs
    if set(checkpoint_dirs).difference(selected):
        raise ValueError("checkpoint override supplied for an unselected policy")
    run_dirs = {
        spec.policy_id: Path(
            checkpoint_dirs.get(
                spec.policy_id, checkpoint_directory(checkpoint_root, config["experiment"]["seed"], spec.policy_id)
            )
        )
        for spec in specs
    }
    for directory in run_dirs.values():
        trained = json.loads((directory / "results.json").read_text())
        if (
            trained.get("checkpoint_kind") != "final"
            or trained.get("epoch") != config["training"]["num_learning_epochs"]
        ):
            raise ValueError(f"evaluation requires a full-budget final checkpoint: {directory}")
    policies = [load_policy(config, spec, run_dirs[spec.policy_id]) for spec in specs]
    true_model = create_model(config["truth"])
    rollout_key, contrast_key, bootstrap_key = scenario_keys(seed, 0, count=3)
    bootstrap_seed = int(random.bits(bootstrap_key, shape=(), dtype=jnp.uint32))
    contrasts = true_model.prior.sample(contrast_key, sample_shape=(settings["num_spce_samples"] - 1,))
    stochastic = settings.get("stochastic", False)
    checkpoint_metadata = {}
    for spec in specs:
        run_dir = run_dirs[spec.policy_id]
        checkpoint_metadata[spec.policy_id] = {
            "path": str(run_dir.resolve()),
            "policy_sha256": _sha256(run_dir / "policy.pkl"),
            "results_sha256": _sha256(run_dir / "results.json"),
            "training": json.loads((run_dir / "results.json").read_text()),
        }
    provenance = {
        "schema_version": SCHEMA_VERSION,
        "numerics": {
            "jax_enable_x64": bool(jax.config.read("jax_enable_x64")),
            "jax_default_matmul_precision": jax.config.values["jax_default_matmul_precision"],
        },
        "status": "running",
        "split": split,
        "evaluation_seed": seed,
        "rollout_key": np.asarray(rollout_key).tolist(),
        "bootstrap_seed": bootstrap_seed,
        "config": config,
        "policies": [asdict(spec) for spec in specs],
        "checkpoints": checkpoint_metadata,
        "dgp": config["truth"],
        "spce_likelihood": config["truth"],
        "spce_contrast_prior": config["truth"],
        "spce_denominator": "generating theta plus K-1 shared true-prior contrasts; all terms use true likelihood",
        "randomization": "shared rollout key, generating theta, base observation noise, and contrast bank across policies",
        "policy_actions": "stochastic" if stochastic else "deterministic mean",
        "policy_input": "raw observation/design histories; no deployment belief updates or access to theta",
        "intervals": "paired trajectory percentile bootstrap, 95%; conditional on checkpoints and shared contrast bank",
        "selection_note": "exploratory comparisons select settings; fresh comparisons require an independently chosen seed",
        "oracle_note": "oracle denotes a policy trained on the true DGP, not a certified optimal policy",
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    write_run_manifest(
        output_dir,
        {"study": config, "evaluation_seed": seed, "split": split, "policy_ids": selected},
        initialization={"kind": "checkpoint_evaluation"},
        seed_convention="fold_in(PRNGKey(evaluation_seed),0), split rollout, contrast and bootstrap keys",
    )
    write_json(output_dir / "metadata.json", provenance)
    started = time.monotonic()
    trajectories, scores, diagnostics, extra_arrays = [], [], [], []
    for spec, policy in zip(specs, policies, strict=True):
        trajectory, utilities = evaluate_policy(
            true_model,
            policy,
            rollout_key,
            contrasts,
            num_trajectories=settings["num_trajectories"],
            horizon=config["training"]["num_time_steps"],
            trajectory_batch_size=settings["trajectory_batch_size"],
            parameter_batch_size=settings["parameter_batch_size"],
            stochastic=stochastic,
        )
        path = jax.tree.map(np.asarray, trajectory)
        if trajectories and not np.array_equal(path.parameters, trajectories[0].parameters):
            raise RuntimeError("matched rollouts produced different generating parameters")
        diagnostic, arrays = trajectory_diagnostics(true_model, trajectory, utilities, settings["num_spce_samples"])
        trajectories.append(path)
        scores.append(np.asarray(utilities))
        diagnostics.append(diagnostic)
        extra_arrays.append(arrays)
        print(
            json.dumps(
                {
                    "policy_id": spec.policy_id,
                    "spce_mean": float(np.mean(scores[-1])),
                    "elapsed_seconds": time.monotonic() - started,
                }
            ),
            flush=True,
        )
    scores = np.stack(scores)
    rows: list[dict[str, Any]] = [{"policy_id": spec.policy_id} for spec in specs]
    for row, spec, diagnostic in zip(rows, specs, diagnostics, strict=True):
        row.update(
            role=spec.role,
            policy_type=spec.role,
            alpha=spec.alpha,
            train_model=spec.train_model,
            true_model=config["truth"],
            **diagnostic,
        )
    nominal_index = selected.index("nominal")
    gain_intervals = paired_mean_summary(
        scores - scores[nominal_index],
        num_draws=settings.get("bootstrap_draws", 2000),
        seed=bootstrap_seed,
    )
    for index, row in enumerate(rows):
        values = scores[index].astype(np.float64)
        delta = values - scores[nominal_index]
        row.update(
            spce_mean=float(values.mean()),
            paired_gain_nats=float(delta.mean()),
            paired_gain_standard_error=float(delta.std(ddof=1) / np.sqrt(len(delta))),
            spce_standard_error=float(values.std(ddof=1) / np.sqrt(len(values))),
            paired_gain_interval_95=[gain_intervals[index]["lower"], gain_intervals[index]["upper"]],
        )
    write_json(output_dir / "summary.json", rows)
    provenance.update(status="complete", diagnostics=rows, evaluation_seconds=time.monotonic() - started)
    extra: dict[str, Any] = {name: np.stack([arrays[name] for arrays in extra_arrays]) for name in extra_arrays[0]}
    np.savez_compressed(
        output_dir / "metrics.npz",
        policy_id=np.asarray(selected),
        policy_type=np.asarray([spec.role for spec in specs]),
        alpha=np.asarray([spec.alpha for spec in specs]),
        spce_utilities=scores,
        true_parameters=trajectories[0].parameters,
        contrast_parameters=np.asarray(contrasts),
        observations=np.stack([path.observations for path in trajectories]),
        designs=np.stack([path.designs for path in trajectories]),
        **extra,
        metadata_json=np.array(json.dumps(provenance, allow_nan=False)),
    )
    write_json(output_dir / "metadata.json", provenance)
    mark_complete(
        output_dir, required=("metrics.npz", "metadata.json", "resolved_config.json", "manifest.json", "summary.json")
    )
    print(json.dumps({"output_dir": str(output_dir)}), flush=True)
    return output_dir


def main(argv: list[str] | None = None) -> Path:
    """Evaluate the saved policies of one training seed on one evaluation bank."""
    from experiments.studies.ces_contamination.study import DEFAULT_CONFIG
    from experiments.studies.ces_contamination.study import configured_policy_specs
    from experiments.studies.ces_contamination.study import read_config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--seed", type=int, help="Training seed of the checkpoint bundle")
    parser.add_argument(
        "--control", action="store_true", help="Evaluate nominal/robust with the assumed model as truth; omit oracle"
    )
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--evaluation-seed", type=int)
    parser.add_argument("--split", choices=("exploratory", "fresh"), default="exploratory")
    parser.add_argument("--policy-id", action="append", dest="policy_ids")
    parser.add_argument("--checkpoint", action="append", default=[], metavar="POLICY_ID=PATH")
    parser.add_argument("--num-trajectories", type=int)
    parser.add_argument("--num-spce-samples", type=int)
    parser.add_argument("--bootstrap-draws", type=int)
    args = parser.parse_args(argv)
    overrides = {}
    for entry in args.checkpoint:
        policy_id, separator, path = entry.partition("=")
        if not separator or not policy_id or not path or policy_id in overrides:
            parser.error("--checkpoint must be a unique POLICY_ID=PATH")
        overrides[policy_id] = Path(path)
    config = read_config(args.config)
    if args.seed is not None:
        if not 0 <= args.seed < 2**32:
            parser.error("--seed must be an unsigned 32-bit integer")
        config["experiment"]["seed"] = args.seed
    if args.control:
        if args.policy_ids is not None and "oracle" in args.policy_ids:
            parser.error("--control excludes the oracle trained under the biased truth")
        config["truth"] = dict(config["model"])
        if args.policy_ids is None:
            args.policy_ids = [spec.policy_id for spec in configured_policy_specs(config) if spec.role != "oracle"]
    for name in ("num_trajectories", "num_spce_samples", "bootstrap_draws"):
        value = getattr(args, name)
        if value is not None:
            config["evaluation"][name] = value
    return evaluate(
        config,
        args.checkpoint_root,
        args.output_dir,
        evaluation_seed=args.evaluation_seed,
        split=args.split,
        policy_ids=args.policy_ids,
        checkpoint_dirs=overrides,
    )


if __name__ == "__main__":
    main()
