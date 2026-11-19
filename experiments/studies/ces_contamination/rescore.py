"""Check contrast-bank sensitivity on saved CES deployment trajectories."""

import argparse
import json
import time
from pathlib import Path

import jax
import numpy as np

from experiments.shared.artifacts import file_hash
from experiments.shared.artifacts import mark_complete
from experiments.shared.artifacts import verify_checksums
from experiments.shared.artifacts import write_json
from experiments.shared.artifacts import write_run_manifest
from experiments.shared.statistics import paired_mean_summary
from experiments.studies.ces_contamination.study import create_model
from robayesed.evaluation import estimate_pointwise_spce_from_trajectories


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bank-seed", type=int, required=True)
    parser.add_argument("--bank-sizes", nargs="+", type=int, default=[262144, 1048576])
    parser.add_argument("--num-trajectories", type=int)
    args = parser.parse_args()
    if not 0 <= args.bank_seed < 2**32 or min(args.bank_sizes) < 2:
        parser.error("invalid bank seed or bank sizes")
    source = args.evaluation_dir
    if not (source / "_SUCCESS").exists():
        raise ValueError("input evaluation is incomplete")
    verify_checksums(source)
    metadata = json.loads((source / "metadata.json").read_text())
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_default_matmul_precision", "highest")
    model = create_model(metadata["dgp"])
    with np.load(source / "metrics.npz") as saved:
        ids = saved["policy_id"].tolist()
        nominal = ids.index("nominal")
        count = args.num_trajectories or len(saved["true_parameters"])
        if not 2 <= count <= len(saved["true_parameters"]):
            raise ValueError("num_trajectories exceeds saved data or is less than two")
        parameters = saved["true_parameters"][:count]
        observations = saved["observations"][:, :count]
        designs = saved["designs"][:, :count]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    provenance = {
        "evaluation_dir": str(source.resolve()),
        "evaluation_metrics_sha256": file_hash(source / "metrics.npz"),
        "evaluation_metadata_sha256": file_hash(source / "metadata.json"),
        "training_seed": metadata["config"]["experiment"]["seed"],
        "evaluation_seed": metadata["evaluation_seed"],
        "bank_seed": args.bank_seed,
        "bank_sizes": args.bank_sizes,
        "num_trajectories": count,
        "dgp": metadata["dgp"],
        "policy_id": ids,
        "interpretation": "Same saved trajectories; nested new true-prior contrast banks; intervals condition on policies and banks.",
    }
    write_run_manifest(
        args.output_dir,
        provenance,
        seed_convention="PRNGKey(bank_seed), prior draw of max(K)-1; smaller banks use prefixes",
    )
    contrasts = model.prior.sample(jax.random.PRNGKey(args.bank_seed), (max(args.bank_sizes) - 1,))
    settings = metadata["config"]["evaluation"]
    rows, scores = [], []
    started = time.monotonic()
    for size in args.bank_sizes:
        bank_scores = []
        for index, policy_id in enumerate(ids):
            values = np.asarray(
                estimate_pointwise_spce_from_trajectories(
                    model.likelihood,
                    parameters,
                    observations[index],
                    designs[index],
                    contrasts[: size - 1],
                    trajectory_batch_size=settings["trajectory_batch_size"],
                    parameter_batch_size=settings["parameter_batch_size"],
                )
            )
            if not np.all(np.isfinite(values)):
                raise FloatingPointError(f"non-finite rescore: {policy_id}, K={size}")
            bank_scores.append(values)
        bank_scores = np.stack(bank_scores)
        intervals = paired_mean_summary(
            bank_scores - bank_scores[nominal], num_draws=settings["bootstrap_draws"], seed=args.bank_seed
        )
        for index, policy_id in enumerate(ids):
            row = dict(
                policy_id=policy_id,
                bank_size=size,
                spce_mean=float(bank_scores[index].mean()),
                paired_gain_nats=intervals[index]["mean"],
                paired_gain_interval_95=[intervals[index]["lower"], intervals[index]["upper"]],
                fraction_within_005_of_ceiling=float(np.mean(bank_scores[index] > np.log(size) - 0.05)),
                elapsed_seconds=time.monotonic() - started,
            )
            rows.append(row)
            print(json.dumps(row), flush=True)
        scores.append(bank_scores)
        write_json(args.output_dir / "summary.json", rows)
    np.savez_compressed(
        args.output_dir / "scores.npz",
        policy_id=np.asarray(ids),
        bank_sizes=np.asarray(args.bank_sizes),
        scores=np.stack(scores),
        contrast_parameters=np.asarray(contrasts),
    )
    mark_complete(args.output_dir, required=("summary.json", "scores.npz", "manifest.json", "resolved_config.json"))


if __name__ == "__main__":
    main()
