"""Save matched HTD trajectories and pointwise scores."""

from __future__ import annotations

import argparse
import json
import os
import uuid
from dataclasses import asdict
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from experiments.shared.artifacts import mark_complete
from experiments.shared.artifacts import write_run_manifest
from experiments.shared.config import report_alphas
from experiments.shared.sampling import scenario_keys
from experiments.studies.htd_lapse_misspecification.study import MODEL_CONVENTIONS
from experiments.studies.htd_lapse_misspecification.study import configured_alphas
from experiments.studies.htd_lapse_misspecification.study import (
    configured_evaluation_seed,
)
from experiments.studies.htd_lapse_misspecification.study import configured_seeds
from experiments.studies.htd_lapse_misspecification.study import create_model
from experiments.studies.htd_lapse_misspecification.study import lapse_dgp_specs
from experiments.studies.htd_lapse_misspecification.study import load_config
from experiments.studies.htd_lapse_misspecification.study import load_policy
from experiments.studies.htd_lapse_misspecification.study import policy_specs
from experiments.studies.htd_lapse_misspecification.study import read_config
from robayesed.envs.models.htd import transform_htd_design
from robayesed.evaluation import estimate_log_report_gains_from_trajectories
from robayesed.evaluation import estimate_pointwise_spce_from_trajectories
from robayesed.evaluation import simulate_trajectories

SCHEMA_VERSION = 1


def evaluate(
    *,
    config_path: Path,
    checkpoint_root: Path,
    output_dir: Path,
    seed: int,
    selected_lapse_probs: tuple[float, ...] | None = None,
    selected_alphas: tuple[float, ...] | None = None,
    spce_only: bool = False,
    num_trajectories: int | None = None,
    num_spce_samples: int | None = None,
    num_report_samples: int | None = None,
    trajectory_batch_size: int | None = None,
    parameter_batch_size: int | None = None,
    num_bootstrap_draws: int | None = None,
) -> Path:
    """Evaluate saved policies; no policy training or online inference runs."""
    config = read_config(config_path)
    if seed not in configured_seeds(config):
        raise ValueError(f"seed {seed} is not configured")
    alphas = configured_alphas(config)
    report_orders = report_alphas(config)
    if selected_alphas is not None:
        selected = configured_alphas({"training": {"sweep": {"alphas": selected_alphas}}})
        if any((alpha not in alphas for alpha in selected)):
            raise ValueError("selected alphas must belong to the configured sweep")
        alphas = selected
    evaluation_seed = configured_evaluation_seed(config)
    axis = config["evaluation"].get("misspecification_axis", "lapse_prob")
    if axis != "lapse_prob":
        raise ValueError("HTD evaluation supports only lapse_prob misspecification")
    dgps = lapse_dgp_specs(config, selected_lapse_probs=selected_lapse_probs)
    model_config = load_config(config_path)
    nominal_model = create_model(model_config)
    if nominal_model.likelihood.lapse_prob != 0.01 or nominal_model.likelihood.inner_exponent != 1.0:
        raise ValueError("nominal evaluation model must have unit exponents and lapse_prob=0.01")
    overrides = {
        "num_trajectories": num_trajectories,
        "num_spce_samples": num_spce_samples,
        "num_report_samples": num_report_samples,
        "trajectory_batch_size": trajectory_batch_size,
        "parameter_batch_size": parameter_batch_size,
        "bootstrap_draws": num_bootstrap_draws,
    }
    settings: dict[str, int] = {}
    for name, override in overrides.items():
        value = config["evaluation"][name] if override is None else override
        minimum = 2 if name in ("num_trajectories", "num_spce_samples") else 1
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
        settings[name] = value
    checkpoint_root = checkpoint_root.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if output_dir.is_relative_to(checkpoint_root) or checkpoint_root.is_relative_to(output_dir):
        raise ValueError("evaluation output must be separate from the checkpoint bundle")
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite output directory: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    attempt = output_dir.with_name(f".{output_dir.name}.attempt-{uuid.uuid4().hex[:8]}")
    attempt.mkdir()
    write_run_manifest(
        attempt,
        {
            "study": config,
            "seed": seed,
            "evaluation": settings,
            "selected_lapse_probs": selected_lapse_probs,
            "policy_alphas": alphas,
            "report_alphas": report_orders,
            "spce_only": spce_only,
        },
        initialization={"kind": "checkpoint_evaluation"},
        seed_convention="scenario=fold_in(PRNGKey(evaluation_seed), configured scenario index); split rollout, contrast and independent report keys",
    )
    all_spce, all_gains, all_parameters = ([], [], [])
    all_designs, all_observations = ([], [])
    report_policy_ids = []
    checkpoint_paths = {}
    checkpoint_fingerprints = {}
    policy_metadata = {}
    try:
        for dgp in dgps:
            print(f"Evaluating {dgp.name}", flush=True)
            dgp_model = create_model(
                model_config,
                outer_exponent=dgp.outer_exponent,
                inner_exponent=dgp.inner_exponent,
                lapse_prob=dgp.lapse_prob,
            )
            specs = policy_specs(checkpoint_root=checkpoint_root, seed=seed, alphas=alphas, dgp=dgp)
            checkpoint_paths[dgp.name] = {spec.policy_id: str(spec.run_dir) for spec in specs}
            checkpoint_fingerprints[dgp.name] = {}
            policy_metadata[dgp.name] = {}
            rollout_key, contrast_key, report_key = scenario_keys(evaluation_seed, dgp.index, count=3)
            contrasts = dgp_model.prior.sample(contrast_key, sample_shape=(settings["num_spce_samples"] - 1,))
            report_bank = (
                None
                if spce_only
                else nominal_model.prior.sample(report_key, sample_shape=(settings["num_report_samples"],))
            )
            spce_samples = []
            policy_designs, policy_observations = ([], [])
            matched_parameters = None
            report_trajectory = None
            report_policy_id = None
            for spec in specs:
                policy = load_policy(spec, seed=seed, model_config=model_config)
                saved_config = json.loads((spec.run_dir / "results.json").read_text())["config"]
                checkpoint_fingerprints[dgp.name][spec.policy_id] = saved_config["config_sha256"]
                policy_metadata[dgp.name][spec.policy_id] = {
                    "role": spec.role,
                    "alpha": spec.alpha,
                    "training_lapse_prob": spec.lapse_prob,
                    "evaluation_lapse_prob": dgp.lapse_prob,
                    "training_inner_exponent": spec.inner_exponent,
                    "training_outer_exponent": spec.outer_exponent,
                    "num_time_steps": model_config.simulation["num_time_steps"],
                    "checkpoint_path": str(spec.run_dir),
                }
                trajectory = simulate_trajectories(
                    rollout_key,
                    dgp_model.prior,
                    dgp_model.likelihood,
                    policy,
                    num_trajectories=settings["num_trajectories"],
                    num_time_steps=model_config.simulation["num_time_steps"],
                    stochastic=False,
                )
                parameter_values = np.asarray(trajectory.parameters)
                if matched_parameters is None:
                    matched_parameters = parameter_values
                elif not np.array_equal(matched_parameters, parameter_values):
                    raise RuntimeError("matched policy rollouts produced different parameters")
                utilities = estimate_pointwise_spce_from_trajectories(
                    dgp_model.likelihood,
                    trajectory.parameters,
                    trajectory.observations,
                    trajectory.designs,
                    contrasts,
                    trajectory_batch_size=settings["trajectory_batch_size"],
                    parameter_batch_size=settings["parameter_batch_size"],
                )
                utilities = np.asarray(utilities)
                if not np.all(np.isfinite(utilities)):
                    raise FloatingPointError(f"non-finite sPCE for {dgp.name}/{spec.policy_id}")
                spce_samples.append(utilities)
                policy_designs.append(np.asarray(trajectory.designs))
                policy_observations.append(np.asarray(trajectory.observations))
                print(f"  {spec.policy_id}: mean sPCE={np.mean(utilities):.6f}", flush=True)
                if spec.role == "oracle" or (dgp.is_nominal and spec.alpha == 1.0):
                    report_trajectory = trajectory
                    report_policy_id = spec.policy_id
            if dgp.is_nominal:
                spce_samples.append(spce_samples[0].copy())
                policy_designs.append(policy_designs[0].copy())
                policy_observations.append(policy_observations[0].copy())
                policy_metadata[dgp.name]["oracle"] = {
                    **policy_metadata[dgp.name]["alpha-1"],
                    "role": "oracle",
                    "reused_nominal": True,
                }
            if report_trajectory is None or report_policy_id is None or matched_parameters is None:
                raise AssertionError("oracle-policy reporting trajectory is missing")
            if not spce_only:
                assert report_bank is not None
                gains = estimate_log_report_gains_from_trajectories(
                    nominal_model.likelihood,
                    report_trajectory.parameters,
                    report_trajectory.observations,
                    report_trajectory.designs,
                    report_bank,
                    alphas=report_orders,
                    trajectory_batch_size=settings["trajectory_batch_size"],
                    parameter_batch_size=settings["parameter_batch_size"],
                )
                gains = np.asarray(gains)
                if not np.all(np.isfinite(gains)):
                    raise FloatingPointError(f"non-finite log-report gain for {dgp.name}")
                for alpha, values in zip(report_orders, gains, strict=True):
                    print(
                        f"  alpha-{alpha:g} log-report gain on {report_policy_id} trajectories: {np.mean(values):+.6f}",
                        flush=True,
                    )
                all_gains.append(gains)
                report_policy_ids.append(report_policy_id)
            all_spce.append(np.stack(spce_samples))
            all_parameters.append(matched_parameters)
            all_designs.append(np.stack(policy_designs))
            all_observations.append(np.stack(policy_observations))
        spce_estimates = np.stack(all_spce)
        report_gains = None if spce_only else np.stack(all_gains)
        designs = np.stack(all_designs)
        np.savez_compressed(
            attempt / "metrics.npz",
            outer_exponents=np.asarray([dgp.outer_exponent for dgp in dgps]),
            evaluation_lapse_probs=np.asarray([dgp.lapse_prob for dgp in dgps]),
            training_lapse_probs=np.asarray([[0.01] * len(alphas) + [dgp.lapse_prob] for dgp in dgps]),
            inner_exponent=np.asarray(1.0),
            dgp_indices=np.asarray([dgp.index for dgp in dgps]),
            alphas=np.asarray(alphas),
            report_alphas=np.asarray(report_orders),
            robust_alphas=np.asarray(alphas[1:]),
            policy_ids=np.asarray([f"alpha-{alpha:g}" for alpha in alphas] + ["oracle"]),
            policy_alphas=np.asarray([*alphas, 1.0]),
            true_parameters=np.stack(all_parameters),
            spce_utilities=spce_estimates,
            **(
                {"log_report_gains": report_gains, "report_trajectory_policy_ids": np.asarray(report_policy_ids)}
                if not spce_only
                else {}
            ),
            designs=designs,
            physical_designs=np.asarray(
                transform_htd_design(jnp.asarray(designs), log_k_mean=nominal_model.likelihood.log_k_mean)
            ),
            observations=np.stack(all_observations),
            num_time_steps=np.asarray(model_config.simulation["num_time_steps"]),
            policy_roles=np.asarray(["nominal"] + ["robust"] * (len(alphas) - 1) + ["oracle"]),
        )
        payload = {
            "schema_version": SCHEMA_VERSION,
            "config_path": str(config_path.resolve()),
            "checkpoint_root": str(checkpoint_root),
            "seed": seed,
            "evaluation_seed": evaluation_seed,
            "dgps": [asdict(dgp) for dgp in dgps],
            "misspecification_axis": axis,
            "alphas": list(alphas),
            "spce_only": spce_only,
            **settings,
            "num_time_steps": model_config.simulation["num_time_steps"],
            "stochastic_policy": False,
            "nominal_model": {
                **MODEL_CONVENTIONS,
                **config["training"]["prior"],
                **config["training"]["model"],
                "outer_exponent": 1.0,
                "lapse_prob": 0.01,
                "log_k_mean": nominal_model.likelihood.log_k_mean,
            },
            "report_trajectory_policy_ids": report_policy_ids,
            "report_definition": "mean(log r_alpha(theta_true|tau) - log r_1(theta_true|tau))",
            "report_prior": "nominal HTD prior; likelihood alone is tempered",
            "report_likelihood": "nominal unit-exponent HTD likelihood with lapse_prob=0.01",
            "report_normalizers": "Monte Carlo with an independent nominal-prior bank; generating theta excluded",
            "spce_likelihood": "true DGP likelihood, with generating theta in corrected denominator",
            "eig_gap_recovered_definition": "mean(spce_alpha - spce_nominal) / mean(spce_oracle - spce_nominal)",
            "uncertainty": "matched-trajectory bootstrap conditional on both parameter banks; normalizer Monte Carlo error and training variability excluded; ratio interval omitted unless oracle gap is positive",
            "checkpoint_paths": checkpoint_paths,
            "checkpoint_config_sha256": checkpoint_fingerprints,
            "policy_metadata": policy_metadata,
            "action_diagnostics": "designs and observations saved in trajectory order; physical_designs contain (D, R)",
            "belief_diagnostics": "not available during history-based pooling-policy rollouts; no evaluation filter is created",
        }
        if spce_only:
            for name in tuple(payload):
                if name.startswith("report_"):
                    del payload[name]
            payload["num_report_samples"] = 0
            payload["uncertainty"] = (
                "matched-trajectory bootstrap conditional on the sPCE contrast bank; parameter-bank Monte Carlo error and training variability excluded; ratio interval omitted unless oracle gap is positive"
            )
        (attempt / "metadata.json").write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
        mark_complete(attempt, required=("metrics.npz", "metadata.json", "resolved_config.json", "manifest.json"))
        os.replace(attempt, output_dir)
    except BaseException:
        print(f"Incomplete evaluation retained at {attempt}", flush=True)
        raise
    print(f"Saved evaluation to {output_dir}", flush=True)
    return output_dir


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.toml"))
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--alphas", type=float, nargs="+", help="select configured alphas, starting with 1.0")
    parser.add_argument("--spce-only", action="store_true", help="skip log-report scoring and its parameter bank")
    parser.add_argument(
        "--lapse-probs", type=float, nargs="+", help="select true lapse probabilities from a lapse-sweep config"
    )
    parser.add_argument("--num-trajectories", type=int)
    parser.add_argument("--num-spce-samples", type=int)
    parser.add_argument("--num-report-samples", type=int)
    parser.add_argument("--trajectory-batch-size", type=int)
    parser.add_argument("--parameter-batch-size", type=int)
    parser.add_argument("--bootstrap-draws", type=int)
    args = parser.parse_args(argv)
    return evaluate(
        config_path=args.config.expanduser().resolve(),
        checkpoint_root=args.checkpoint_root,
        output_dir=args.output_dir,
        seed=args.seed,
        selected_alphas=tuple(args.alphas) if args.alphas is not None else None,
        spce_only=args.spce_only,
        selected_lapse_probs=tuple(args.lapse_probs) if args.lapse_probs is not None else None,
        num_trajectories=args.num_trajectories,
        num_spce_samples=args.num_spce_samples,
        num_report_samples=args.num_report_samples,
        trajectory_batch_size=args.trajectory_batch_size,
        parameter_batch_size=args.parameter_batch_size,
        num_bootstrap_draws=args.bootstrap_draws,
    )


if __name__ == "__main__":
    main()
