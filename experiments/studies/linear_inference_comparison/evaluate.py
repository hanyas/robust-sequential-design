"""Compare saved Kalman and IBIS policies on matched linear-model trajectories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.shared.artifacts import file_hash
from experiments.shared.artifacts import mark_complete
from experiments.shared.artifacts import verify_checksums
from experiments.shared.artifacts import write_json
from experiments.shared.artifacts import write_run_manifest
from experiments.shared.config import read_toml
from experiments.shared.sampling import scenario_keys
from experiments.studies.linear_inference_comparison.study import build_policy
from robayesed.envs import create_linear_ssm
from robayesed.evaluation import linear_gaussian
from robayesed.evaluation import simulate_trajectories
from robayesed.utils import load_module_state


def evaluate(config: dict, checkpoint_root: Path, output_dir: Path) -> Path:
    """Save pointwise deployment scores using one true model and parameter bank."""
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite evaluation: {output_dir}")
    settings = config["evaluation"]
    checkpoints = sorted(
        path.parent for path in checkpoint_root.rglob("_SUCCESS") if (path.parent / "policy.pkl").is_file()
    )
    if not checkpoints:
        raise ValueError("no completed checkpoints found")
    model = create_linear_ssm()
    rollout_key, contrast_key = scenario_keys(settings["evaluation_seed"], 0, count=2)
    contrasts = model.prior.sample(contrast_key, sample_shape=(settings["num_spce_samples"] - 1,))
    scores, identities, matched_parameters = [], [], None
    for directory in checkpoints:
        verify_checksums(directory)
        saved = json.loads((directory / "results.json").read_text())["config"]
        if "run" not in saved:
            # The original inference-comparison runner persisted a flat record.
            saved = {
                section: {name: saved[name] for name in values if name in saved}
                for section, values in config.items()
                if isinstance(values, dict)
            }
        if saved["simulation"]["num_time_steps"] != config["simulation"]["num_time_steps"]:
            raise ValueError(f"checkpoint horizon differs: {directory}")
        policy = build_policy(saved, model)
        load_module_state(directory / "policy.pkl", policy)
        path = simulate_trajectories(
            rollout_key,
            model.prior,
            model.likelihood,
            policy,
            num_trajectories=settings["num_trajectories"],
            num_time_steps=config["simulation"]["num_time_steps"],
            stochastic=False,
        )
        parameters = np.asarray(path.parameters)
        if matched_parameters is not None and not np.array_equal(matched_parameters, parameters):
            raise RuntimeError("policies did not receive matched generating parameters")
        matched_parameters = parameters
        values = linear_gaussian.estimate_pointwise_spce(
            model.likelihood,
            path.parameters,
            path.observations,
            path.designs,
            contrasts,
            reference_parameter=model.prior.mean,
            trajectory_batch_size=settings["trajectory_batch_size"],
        )
        scores.append(np.asarray(values))
        identities.append(
            {
                "seed": saved["run"]["seed"],
                "backend": saved["run"]["backend"],
                "num_belief_particles": saved["simulation"]["num_belief_particles"],
                "num_kernel_moves": saved["ibis"]["num_kernel_moves"],
                "path": str(directory.resolve()),
                "policy_sha256": file_hash(directory / "policy.pkl"),
                "results_sha256": file_hash(directory / "results.json"),
            }
        )
    assert matched_parameters is not None
    output_dir.mkdir(parents=True, exist_ok=False)
    write_run_manifest(
        output_dir,
        config,
        initialization={"kind": "checkpoint_evaluation"},
        seed_convention="split(fold_in(PRNGKey(evaluation_seed),0),2); common rollout and contrast keys",
    )
    np.savez_compressed(
        output_dir / "metrics.npz",
        spce_utilities=np.stack(scores),
        true_parameters=matched_parameters,
        contrast_parameters=np.asarray(contrasts),
    )
    write_json(
        output_dir / "metadata.json",
        {
            "schema_version": 1,
            "config": config,
            "policies": identities,
            "true_model": "nominal linear Gaussian",
            "score_model": "same true linear Gaussian model",
            "randomization": "common rollout key and contrast bank across every policy and training seed",
            "stochastic_policy": False,
        },
    )
    mark_complete(output_dir, required=("metrics.npz", "metadata.json", "resolved_config.json", "manifest.json"))
    return output_dir


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.toml"))
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-trajectories", type=int)
    parser.add_argument("--num-spce-samples", type=int)
    args = parser.parse_args(argv)
    config = read_toml(args.config)
    for name in ("num_trajectories", "num_spce_samples"):
        value = getattr(args, name)
        if value is not None:
            if value < 2:
                parser.error(f"{name} must be at least two")
            config["evaluation"][name] = value
    return evaluate(config, args.checkpoint_root, args.output_dir)


if __name__ == "__main__":
    main()
