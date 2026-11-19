"""Deploy saved policies under a study's true process and save matched pointwise sPCE."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import random

from experiments.shared.artifacts import file_hash
from experiments.shared.artifacts import mark_complete
from experiments.shared.artifacts import write_json
from experiments.shared.artifacts import write_run_manifest
from experiments.shared.provenance import capture_source_manifest
from experiments.shared.study import STUDIES
from experiments.shared.study import Study
from experiments.shared.study import configured_policy_specs
from experiments.shared.study import load_policy
from experiments.shared.study import load_study
from experiments.shared.study import read_config
from robayesed.evaluation import estimate_pointwise_spce_from_trajectories
from robayesed.evaluation import simulate_trajectories

SEED_CONVENTION = "split(fold_in(PRNGKey(evaluation_seed), 0), 3) gives the rollout and contrast keys"


def scenario_keys(seed: int, scenario_index: int, *, count: int):
    """Split the keys shared by every policy evaluated on one bank.

    Args:
        seed: int
            Evaluation bank seed.
        scenario_index: int
            Scenario index folded into the seed.
        count: int
            Number of keys; the paper banks use three.

    Returns:
        Array
            ``count`` keys split from ``fold_in(PRNGKey(seed), scenario_index)``.
    """
    return random.split(random.fold_in(random.PRNGKey(seed), scenario_index), count)


def evaluate_policy(
    true_model, policy, rollout_key, contrasts, *, num_trajectories, horizon, trajectory_batch_size, parameter_batch_size
):
    """Roll out a policy's mean designs under the true model and score each trajectory by true-model sPCE.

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
        stochastic=False,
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


def evaluate(
    study: Study,
    config: dict,
    checkpoints: dict[str, Path],
    output_dir: Path | str,
    *,
    evaluation_seed: int,
    split: str,
) -> Path:
    """Evaluate saved policies of one training seed on one evaluation bank.

    Args:
        study: Study
            Study hooks.
        config: dict
            Study configuration whose ``experiment.seed`` is the training seed of the checkpoints.
        checkpoints: dict[str, Path]
            Checkpoint directory per policy identifier, in evaluation order; must include ``nominal``.
        output_dir: Path | str
            New evaluation directory.
        evaluation_seed: int
            Evaluation bank seed.
        split: str
            ``exploratory`` or ``fresh``.

    Returns:
        Path
            The completed evaluation directory.
    """
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"evaluation output already exists: {output_dir}")
    settings = config["evaluation"]
    numerics = {"enable_x64": settings["enable_x64"], "matmul_precision": settings["matmul_precision"]}
    if type(numerics["enable_x64"]) is not bool or numerics["matmul_precision"] not in ("default", "high", "highest"):
        raise ValueError("invalid evaluation precision settings")
    # Deployment arithmetic is set before any array is created, including for direct API calls.
    jax.config.update("jax_enable_x64", numerics["enable_x64"])
    jax.config.update("jax_default_matmul_precision", numerics["matmul_precision"])
    if type(evaluation_seed) is not int or not 0 <= evaluation_seed < 2**32:
        raise ValueError("evaluation seed must be an unsigned 32-bit integer")
    if split not in ("exploratory", "fresh"):
        raise ValueError("split must be exploratory or fresh")
    for name, minimum in (
        ("num_trajectories", 2),
        ("num_spce_samples", 2),
        ("trajectory_batch_size", 1),
        ("parameter_batch_size", 1),
    ):
        if type(settings[name]) is not int or settings[name] < minimum:
            raise ValueError(f"evaluation.{name} must be an integer >= {minimum}")
    study.deployment_condition(config["model"], config["truth"])
    available = {spec.policy_id: spec for spec in configured_policy_specs(study, config)}
    if "nominal" not in checkpoints or set(checkpoints).difference(available):
        raise ValueError(f"checkpoints must include nominal and only configured policies: {list(available)}")
    specs = [available[policy_id] for policy_id in checkpoints]
    run_dirs = {policy_id: Path(path) for policy_id, path in checkpoints.items()}
    policies = [load_policy(study, config, spec, run_dirs[spec.policy_id]) for spec in specs]
    true_model = study.create_model(config["truth"])
    rollout_key, contrast_key, _ = scenario_keys(evaluation_seed, 0, count=3)
    contrasts = true_model.prior.sample(contrast_key, sample_shape=(settings["num_spce_samples"] - 1,))
    checkpoint_metadata = {
        policy_id: {
            "path": str(run_dir.resolve()),
            "policy_sha256": file_hash(run_dir / "policy.pkl"),
            "training": json.loads((run_dir / "results.json").read_text()),
        }
        for policy_id, run_dir in run_dirs.items()
    }
    metadata = {
        "schema_version": 1,
        "status": "running",
        "split": split,
        "evaluation_seed": evaluation_seed,
        "rollout_key": np.asarray(rollout_key).tolist(),
        "numerics": numerics,
        "config": config,
        "policies": [asdict(spec) for spec in specs],
        "checkpoints": checkpoint_metadata,
        "dgp": config["truth"],
        "spce_likelihood": config["truth"],
        "spce_contrast_prior": config["truth"],
        "spce_denominator": "generating theta plus K-1 shared true-prior contrasts; all terms use true likelihood",
        "policy_actions": "deterministic mean",
        "policy_input": "raw observation/design histories; no deployment belief updates or access to theta",
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    write_run_manifest(
        output_dir,
        {"study": config, "evaluation_seed": evaluation_seed, "split": split, "policy_ids": list(checkpoints)},
        seed_convention=SEED_CONVENTION,
        provenance=capture_source_manifest(),
    )
    write_json(output_dir / "metadata.json", metadata)
    started = time.monotonic()
    ceiling = float(np.log(settings["num_spce_samples"]))
    trajectories, scores, rows, extra_arrays = [], [], [], []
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
        )
        path = jax.tree.map(np.asarray, trajectory)
        if trajectories and not np.array_equal(path.parameters, trajectories[0].parameters):
            raise RuntimeError("matched rollouts produced different generating parameters")
        summary, arrays = study.trajectory_diagnostics(true_model, trajectory)
        utilities = np.asarray(utilities)
        trajectories.append(path)
        scores.append(utilities)
        extra_arrays.append(arrays)
        rows.append(
            {
                "policy_id": spec.policy_id,
                "role": spec.role,
                "alpha": spec.alpha,
                "spce_mean": float(utilities.mean()),
                **summary,
                "spce_ceiling": ceiling,
                "spce_fraction_within_005_of_ceiling": float(np.mean(utilities >= ceiling - 0.05)),
            }
        )
        print(json.dumps({**rows[-1], "elapsed_seconds": time.monotonic() - started}), flush=True)
    metadata.update(status="complete", diagnostics=rows, evaluation_seconds=time.monotonic() - started)
    extra = {name: np.stack([arrays[name] for arrays in extra_arrays]) for name in extra_arrays[0]}
    np.savez_compressed(
        output_dir / "metrics.npz",
        policy_id=np.asarray(list(checkpoints)),
        alpha=np.asarray([spec.alpha for spec in specs]),
        spce_utilities=np.stack(scores),
        true_parameters=trajectories[0].parameters,
        contrast_parameters=np.asarray(contrasts),
        observations=np.stack([path.observations for path in trajectories]),
        designs=np.stack([path.designs for path in trajectories]),
        **extra,
        metadata_json=np.array(json.dumps(metadata, allow_nan=False)),
    )
    write_json(output_dir / "metadata.json", metadata)
    mark_complete(output_dir, required=("metrics.npz", "metadata.json", "resolved_config.json", "manifest.json"))
    print(json.dumps({"output_dir": str(output_dir)}), flush=True)
    return output_dir


def parse_checkpoints(entries: list[str]) -> dict[str, Path]:
    """Parse ``POLICY_ID=PATH`` arguments, keeping their order.

    Args:
        entries: list[str]
            Command-line ``--checkpoint`` values.

    Returns:
        dict[str, Path]
            Checkpoint directory per policy identifier.
    """
    checkpoints = {}
    for entry in entries:
        policy_id, separator, path = entry.partition("=")
        if not separator or not policy_id or not path or policy_id in checkpoints:
            raise ValueError(f"--checkpoint must be a unique POLICY_ID=PATH, got {entry!r}")
        checkpoints[policy_id] = Path(path)
    return checkpoints


def main(argv: list[str] | None = None) -> Path:
    """Evaluate the saved policies of one training seed on one evaluation bank."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=STUDIES, required=True)
    parser.add_argument("--config", type=Path, help="study configuration; the study's config.toml by default")
    parser.add_argument("--seed", type=int, required=True, help="training seed of the checkpoints")
    parser.add_argument("--objective", choices=("sibson", "arimoto"), help="objective overriding experiment.objective")
    parser.add_argument("--checkpoint", action="append", required=True, metavar="POLICY_ID=PATH")
    parser.add_argument("--evaluation-seed", type=int, required=True)
    parser.add_argument("--split", choices=("exploratory", "fresh"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    study = load_study(args.study)
    config = read_config(study, args.config, seed=args.seed, objective=args.objective)
    return evaluate(
        study,
        config,
        parse_checkpoints(args.checkpoint),
        args.output_dir,
        evaluation_seed=args.evaluation_seed,
        split=args.split,
    )


if __name__ == "__main__":
    main()
