"""Simulate matched trajectories and save pointwise prior-contamination scores."""

from __future__ import annotations

import argparse
import json
import os
import uuid
from dataclasses import asdict
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from jax import random

from experiments.shared.artifacts import file_hash
from experiments.shared.artifacts import mark_complete
from experiments.shared.artifacts import write_run_manifest
from experiments.shared.config import information_objective
from experiments.studies.linear_prior_contamination.study import configured_alphas
from experiments.studies.linear_prior_contamination.study import (
    configured_evaluation_seed,  # fmt: skip
)
from experiments.studies.linear_prior_contamination.study import create_dgp_model
from experiments.studies.linear_prior_contamination.study import load_policy
from experiments.studies.linear_prior_contamination.study import mixture_dgp_specs
from experiments.studies.linear_prior_contamination.study import policy_specs
from experiments.studies.linear_prior_contamination.study import read_config
from robayesed.envs import create_linear_ssm
from robayesed.evaluation import linear_gaussian
from robayesed.evaluation import simulate_trajectories
from robayesed.policy import UniformPoolingPolicy

SCHEMA_VERSION = 11


def evaluate(
    *,
    config_path: Path,
    checkpoint_root: Path,
    output_dir: Path,
    seed: int,
    selected_weights: tuple[float, ...] | None = None,
    num_trajectories: int | None = None,
    num_spce_samples: int | None = None,
    trajectory_batch_size: int | None = None,
    num_bootstrap_draws: int | None = None,
) -> Path:
    """Score trained policies and a uniform-random EIG baseline under the true DGP."""
    config = read_config(config_path)
    if seed not in tuple(map(int, config["experiment"]["seeds"])):
        raise ValueError(f"seed {seed} is not configured")
    alphas = configured_alphas(config)
    evaluation_seed = configured_evaluation_seed(config)
    dgps = mixture_dgp_specs(config, selected_weights=selected_weights)
    evaluation = config["evaluation"]
    num_trajectories = int(evaluation["num_trajectories"] if num_trajectories is None else num_trajectories)
    num_spce_samples = int(evaluation["num_spce_samples"] if num_spce_samples is None else num_spce_samples)
    trajectory_batch_size = int(
        evaluation["trajectory_batch_size"] if trajectory_batch_size is None else trajectory_batch_size
    )
    num_bootstrap_draws = int(
        config["report"]["bootstrap_draws"] if num_bootstrap_draws is None else num_bootstrap_draws
    )
    num_time_steps = int(config["experiment"]["num_time_steps"])
    if num_trajectories < 2 or num_spce_samples < 2:
        raise ValueError("evaluation requires at least two trajectories and two sPCE samples")
    if trajectory_batch_size <= 0 or num_bootstrap_draws <= 0:
        raise ValueError("trajectory batch size and bootstrap draw count must be positive")
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite output directory: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    attempt_dir = output_dir.with_name(f".{output_dir.name}.attempt-{uuid.uuid4().hex[:8]}")
    attempt_dir.mkdir()
    write_run_manifest(
        attempt_dir,
        {
            "study": config,
            "seed": seed,
            "num_trajectories": num_trajectories,
            "num_spce_samples": num_spce_samples,
            "trajectory_batch_size": trajectory_batch_size,
            "selected_weights": selected_weights,
        },
        initialization={"kind": "checkpoint_evaluation"},
        seed_convention="split PRNGKey(evaluation_seed) into rollout and contrast keys; reuse across all policies, training seeds, objectives, and scenarios",
    )
    rollout_key, contrast_key = random.split(random.PRNGKey(evaluation_seed))
    nominal_model = create_linear_ssm(
        prior_mean=jnp.asarray(config["model"]["prior_mean"]),
        prior_std=jnp.asarray(config["model"]["prior_std"]),
    )
    uniform = UniformPoolingPolicy(low=-jnp.ones(nominal_model.design_dim), high=jnp.ones(nominal_model.design_dim))
    all_spce = []
    all_log_scores = []
    all_true_parameters = []
    report_policies = []
    checkpoint_paths: dict[str, dict[str, str]] = {}
    try:
        for dgp in dgps:
            print(f"Evaluating {dgp.name}", flush=True)
            dgp_model = create_dgp_model(dgp)
            specs = policy_specs(checkpoint_root=checkpoint_root, seed=seed, alphas=alphas, dgp=dgp)
            policies = [(spec, load_policy(spec, seed=seed, dgp=dgp)) for spec in specs]
            checkpoint_paths[dgp.name] = {spec.policy_id: str(spec.run_dir.resolve()) for spec, _ in policies}
            contrasts = dgp_model.prior.sample(contrast_key, sample_shape=(num_spce_samples - 1,))
            spce_samples = []
            log_score_samples = []
            scenario_reports = []
            matched_parameters = None
            for spec, policy in policies:
                # Every policy faces the same true prior and likelihood in this scenario.
                parameters, observations, designs = simulate_trajectories(
                    rollout_key,
                    dgp_model.prior,
                    dgp_model.likelihood,
                    policy,
                    num_trajectories=num_trajectories,
                    num_time_steps=num_time_steps,
                    stochastic=False,
                )
                parameter_values = np.asarray(parameters, dtype=np.float32)
                if matched_parameters is None:
                    matched_parameters = parameter_values
                elif not np.array_equal(matched_parameters, parameter_values):
                    raise RuntimeError("matched policy rollouts produced different parameters")
                utilities = linear_gaussian.estimate_pointwise_spce(
                    dgp_model.likelihood,
                    parameters,
                    observations,
                    designs,
                    contrasts,
                    reference_parameter=jnp.asarray(dgp.nominal_mean),
                    trajectory_batch_size=trajectory_batch_size,
                )
                utilities.block_until_ready()
                spce_samples.append(np.asarray(utilities, dtype=np.float32))
                print(f"  {spec.policy_id}: mean sPCE={float(jnp.mean(utilities)):.6f}", flush=True)
                if spec.role == "robust":
                    trained = json.loads((spec.run_dir / "results.json").read_text())["config"]
                    objective = information_objective(trained)
                    alpha = float(trained["alpha"])
                    report = linear_gaussian.terminal_belief(
                        nominal_model.prior,
                        nominal_model.likelihood,
                        observations,
                        designs,
                        alpha=alpha,
                        objective=objective,
                    )
                    scores = np.asarray(linear_gaussian.gaussian_log_probability(parameters, report), dtype=np.float32)
                    if not np.all(np.isfinite(scores)):
                        raise FloatingPointError(f"non-finite log scores for {dgp.name}/{spec.policy_id}")
                    log_score_samples.append(scores)
                    scenario_reports.append({"policy_id": spec.policy_id, "alpha": alpha, "objective": objective})
                    print(f"  {spec.policy_id} ({objective}): mean log score={float(np.mean(scores)):.6f}", flush=True)
            if dgp.weight == 0.0:
                spce_samples.append(spce_samples[0].copy())
            if matched_parameters is None:
                raise AssertionError("evaluation trajectories are missing")
            parameters, observations, designs = simulate_trajectories(
                rollout_key,
                dgp_model.prior,
                dgp_model.likelihood,
                uniform,
                num_trajectories=num_trajectories,
                num_time_steps=num_time_steps,
                stochastic=True,
            )
            if not np.array_equal(matched_parameters, np.asarray(parameters, dtype=np.float32)):
                raise RuntimeError("uniform-policy rollout produced different parameters")
            uniform_scores = np.asarray(
                linear_gaussian.estimate_pointwise_spce(
                    dgp_model.likelihood,
                    parameters,
                    observations,
                    designs,
                    contrasts,
                    reference_parameter=jnp.asarray(dgp.nominal_mean),
                    trajectory_batch_size=trajectory_batch_size,
                ),
                dtype=np.float32,
            )
            spce_samples.insert(-1, uniform_scores)
            print(f"  random_uniform: mean sPCE={float(np.mean(uniform_scores)):.6f}", flush=True)
            if report_policies and scenario_reports != report_policies:
                raise ValueError("robust policy reporting definitions changed between scenarios")
            report_policies = scenario_reports
            all_spce.append(np.stack(spce_samples))
            all_log_scores.append(np.stack(log_score_samples))
            all_true_parameters.append(matched_parameters)
        weights = tuple((dgp.weight for dgp in dgps))
        spce_estimates = np.stack(all_spce)
        log_scores = np.stack(all_log_scores)
        policy_ids = tuple([f"alpha-{alpha:g}" for alpha in alphas] + ["random_uniform", "oracle"])
        np.savez_compressed(
            attempt_dir / "metrics.npz",
            mixture_weights=np.asarray(weights),
            contamination_kind=np.asarray(dgps[0].contamination_kind),
            mixture_assignment=np.asarray(dgps[0].mixture_assignment),
            report_alphas=np.asarray([policy["alpha"] for policy in report_policies]),
            report_objectives=np.asarray([policy["objective"] for policy in report_policies]),
            report_policy_ids=np.asarray([policy["policy_id"] for policy in report_policies]),
            robust_alphas=np.asarray(alphas[1:]),
            policy_ids=np.asarray(policy_ids),
            true_parameters=np.stack(all_true_parameters),
            spce_utilities=spce_estimates,
            log_scores=log_scores,
        )
        payload = {
            "schema_version": SCHEMA_VERSION,
            "config_path": str(config_path.resolve()),
            "checkpoint_root": str(checkpoint_root.resolve()),
            "seed": seed,
            "evaluation_seed": evaluation_seed,
            "dgps": [asdict(dgp) for dgp in dgps],
            "alphas": list(alphas),
            "num_trajectories": num_trajectories,
            "num_time_steps": num_time_steps,
            "num_spce_samples": num_spce_samples,
            "trajectory_batch_size": trajectory_batch_size,
            "num_bootstrap_draws": num_bootstrap_draws,
            "policy_stochastic": {policy_id: policy_id == "random_uniform" for policy_id in policy_ids},
            "random_policy": {
                "policy_id": "random_uniform",
                "distribution": "independent uniform designs at every step",
                "low": np.asarray(uniform.head.low).tolist(),
                "high": np.asarray(uniform.head.high).tolist(),
            },
            "contamination_kind": dgps[0].contamination_kind,
            "mixture_assignment": dgps[0].mixture_assignment,
            "report_policies": report_policies,
            "report_definition": "mean(log r_objective,alpha(theta_true|tau_policy)); each robust policy uses its own trajectories and trained alpha/objective",
            "report_prior": "nominal Gaussian prior; Sibson tempers the likelihood, Arimoto tempers the joint prior-likelihood",
            "report_likelihood": "nominal linear-Gaussian likelihood",
            "eig_gap_recovered_definition": "mean(spce_policy - spce_nominal) / mean(spce_oracle - spce_nominal)",
            "uncertainty": "matched-trajectory bootstrap, conditional on the shared sPCE contrast bank; the EIG-ratio interval is omitted unless the bootstrap oracle gap is positive",
            "checkpoint_paths": checkpoint_paths,
            "checkpoint_hashes": {
                scenario: {
                    policy_id: {
                        filename: file_hash(Path(path) / filename) for filename in ("policy.pkl", "results.json")
                    }
                    for policy_id, path in paths.items()
                }
                for scenario, paths in checkpoint_paths.items()
            },
        }
        (attempt_dir / "metadata.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        mark_complete(attempt_dir, required=("metrics.npz", "metadata.json", "resolved_config.json", "manifest.json"))
        os.replace(attempt_dir, output_dir)
    except BaseException:
        print(f"Incomplete evaluation retained at {attempt_dir}", flush=True)
        raise
    print(f"Saved evaluation to {output_dir}", flush=True)
    return output_dir


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.toml"))
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--seed", type=int, default=37, help="training seed identifying checkpoints; evaluation uses evaluation.seed"
    )
    parser.add_argument("--weights", type=float, nargs="+")
    parser.add_argument("--num-trajectories", type=int)
    parser.add_argument("--num-spce-samples", type=int)
    parser.add_argument("--trajectory-batch-size", type=int)
    parser.add_argument("--bootstrap-draws", type=int)
    return parser


def main(argv: list[str] | None = None) -> Path:
    args = _build_parser().parse_args(argv)
    return evaluate(
        config_path=args.config.expanduser().resolve(),
        checkpoint_root=args.checkpoint_root.expanduser().resolve(),
        output_dir=args.output_dir.expanduser().resolve(),
        seed=args.seed,
        selected_weights=tuple(args.weights) if args.weights is not None else None,
        num_trajectories=args.num_trajectories,
        num_spce_samples=args.num_spce_samples,
        trajectory_batch_size=args.trajectory_batch_size,
        num_bootstrap_draws=args.bootstrap_draws,
    )


if __name__ == "__main__":
    main()
