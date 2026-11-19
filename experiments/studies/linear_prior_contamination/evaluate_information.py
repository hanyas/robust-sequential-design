"""Rescore saved deterministic trajectories with exact true-mixture KL increments."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def direct_log_marginals(likelihood, observations, designs, means, covariances):
    """Independently integrate complete paths using a square-root QR regression."""
    import jax
    import numpy as np

    H, h, R = map(np.asarray, jax.vmap(jax.vmap(likelihood.statistics))(observations[:, :-1], designs))
    noise_chol = np.linalg.cholesky(R)
    whitened_H = np.linalg.solve(noise_chol, H)
    whitened_y = np.linalg.solve(noise_chol, (np.asarray(observations[:, 1:]) - h)[..., None])[..., 0]
    count, horizon, obs_dim = whitened_y.shape
    dimension = H.shape[-1]
    normalization = -0.5 * horizon * obs_dim * np.log(2 * np.pi)
    normalization -= np.log(np.diagonal(noise_chol, axis1=-2, axis2=-1)).sum(axis=(1, 2))
    logs = []
    for mean, covariance in zip(means, covariances, strict=True):
        prior_chol = np.linalg.cholesky(covariance)
        x = (whitened_H @ prior_chol).reshape(count, -1, dimension)
        y = (whitened_y - whitened_H @ mean).reshape(count, -1)
        system = np.concatenate((np.broadcast_to(np.eye(dimension), (count, dimension, dimension)), x), axis=1)
        response = np.concatenate((np.zeros((count, dimension)), y), axis=1)
        q, upper = np.linalg.qr(system, mode="reduced")
        fitted = np.linalg.solve(upper, np.einsum("nmp,nm->np", q, response)[..., None])[..., 0]
        residual = response - np.einsum("nmp,np->nm", system, fitted)
        logs.append(
            normalization
            - np.log(np.abs(np.diagonal(upper, axis1=-2, axis2=-1))).sum(axis=1)
            - 0.5 * (residual**2).sum(axis=1)
        )
    return np.stack(logs, axis=1)


def evaluate_worker(campaign: Path, worker: int, workers: int) -> None:
    """Score one disjoint set of policy families using the saved simulation banks."""
    import functools
    import jax
    import jax.numpy as jnp
    import numpy as np
    from scipy.special import logsumexp

    from experiments.shared.artifacts import file_hash, mark_complete, verify_checksums, write_json
    from robayesed.envs.models.linear import LinearLikelihood
    from robayesed.evaluation.mixture import information_gain_increments

    settings = read(campaign / "campaign.json")
    artifacts = campaign.parents[2]
    output = artifacts / settings["output"]
    for name, expected in settings["source_manifests"].items():
        assert file_hash(artifacts / name) == expected, name
    repository = Path(__file__).resolve().parents[3]
    for name, expected in read(campaign / "scoring-source-manifest.json").items():
        assert file_hash(repository / name) == expected, name
    assert jax.default_backend() == "cpu"
    jax.config.update("jax_enable_x64", True)
    likelihood = LinearLikelihood()
    score = jax.jit(functools.partial(information_gain_increments, likelihood))
    means = jnp.asarray([settings["nominal_mean"], settings["contamination_mean"]], dtype=jnp.float64)
    covariances = jnp.stack(
        [
            jnp.diag(jnp.asarray(s, dtype=jnp.float64) ** 2)
            for s in (settings["nominal_std"], settings["contamination_std"])
        ]
    )
    count, horizon = settings["num_trajectories"], settings["evaluation_horizon"]
    assert count == 4096 and horizon == 50 and settings["stochastic"] is False
    numerical_checks = []
    completed = 0
    start_all = time.monotonic()
    for case in settings["cases"][worker::workers]:
        log_weights = jnp.log(jnp.asarray([1 - case["weight"], case["weight"]]))
        for seed in case["training_seeds"]:
            for evaluation_seed in settings["evaluation_seeds"]:
                source = artifacts / case["source"] / f"cells/train-{seed}/eval-{evaluation_seed}"
                target = output / case["id"] / f"cells/train-{seed}/eval-{evaluation_seed}"
                if (target / "_SUCCESS").exists():
                    verify_checksums(target)
                    saved = read(target / "metadata.json")
                    assert saved["source_checksums_sha256"] == file_hash(source / "checksums.json")
                    assert saved["policy_sha256"] == case["policies"][str(seed)]["sha256"]
                    completed += 1
                    continue
                start = time.monotonic()
                assert (source / "_SUCCESS").exists(), source
                verify_checksums(source)
                metadata = read(source / "metadata.json")
                assert metadata["policy_sha256"] == case["policies"][str(seed)]["sha256"], source
                assert metadata["training_seed"] == seed and metadata["evaluation_seed"] == evaluation_seed
                assert metadata["stochastic"] is False and metadata["num_time_steps"] == horizon
                assert metadata["contamination_weight"] == case["weight"]
                assert metadata["contamination_mean"] == settings["contamination_mean"]
                assert metadata["contamination_std"] == settings["contamination_std"]
                assert metadata["slew_rate"] == metadata["entropy_bonus"] == 0
                with np.load(source / "metrics.npz") as data:
                    observations, designs, parameters = data["observations"], data["designs"], data["true_parameters"]
                    previous_spce = data["spce"]
                assert hashlib.sha256(parameters.tobytes()).hexdigest() == metadata["parameter_sha256"]
                assert observations.shape == (count, horizon + 1, 2) and designs.shape == (count, horizon, 1)
                obs = jnp.asarray(observations, dtype=jnp.float64)
                des = jnp.asarray(designs, dtype=jnp.float64)
                values = score(obs, des, log_weights=log_weights, means=means, covariances=covariances)
                total, component, within, predictive = map(np.asarray, values)
                assert all(np.isfinite(v).all() for v in (total, component, within, predictive))
                assert min(total.min(), component.min(), within.min()) > -1e-8
                np.testing.assert_allclose(total, component + within, atol=1e-12, rtol=1e-12)
                # Check every cell's most strongly excited paths with a separate
                # full-history Gaussian integral, not the recursive filter.
                indices = np.unique(
                    [0, int(np.argmax(np.max(np.abs(observations), axis=(1, 2)))), int(np.argmax(total.sum(axis=1)))]
                )
                direct = logsumexp(
                    direct_log_marginals(
                        likelihood, obs[indices], des[indices], np.asarray(means), np.asarray(covariances)
                    )
                    + np.asarray(log_weights),
                    axis=1,
                )
                error = np.max(np.abs(predictive[indices].sum(axis=1) - direct))
                np.testing.assert_allclose(predictive[indices].sum(axis=1), direct, atol=2e-7, rtol=1e-9)
                numerical_checks.append(float(error))
                target.mkdir(parents=True, exist_ok=True)
                # Keep trajectory totals for paired comparisons and step means
                # for inspection; full increments are reproducible from source paths.
                np.savez_compressed(
                    target / "metrics.npz",
                    information_gain=total.sum(axis=1),
                    component_information=component.sum(axis=1),
                    within_component_information=within.sum(axis=1),
                    mean_information_increments=total.mean(axis=0),
                    mean_component_increments=component.mean(axis=0),
                )
                result = dict(
                    training_seed=seed,
                    evaluation_seed=evaluation_seed,
                    policy_sha256=metadata["policy_sha256"],
                    training_alpha=case["alpha"],
                    role=case["role"],
                    parameter_sha256=metadata["parameter_sha256"],
                    contamination_weight=case["weight"],
                    source=str(source.relative_to(artifacts)),
                    source_checksums_sha256=file_hash(source / "checksums.json"),
                    mean_information_gain=float(total.sum(axis=1).mean()),
                    mean_component_information=float(component.sum(axis=1).mean()),
                    mean_within_component_information=float(within.sum(axis=1).mean()),
                    previous_mean_spce=float(previous_spce.mean()),
                    backend="cpu",
                    scoring_dtype="float64",
                    num_trajectories=count,
                    num_time_steps=horizon,
                    stochastic=False,
                    prior="common true Gaussian-mixture prior",
                    scoring_alpha=1.0,
                    direct_log_marginal_max_error=float(error),
                    elapsed_seconds=time.monotonic() - start,
                )
                write_json(target / "metadata.json", result)
                mark_complete(target, required=("metrics.npz", "metadata.json"))
                completed += 1
            write_json(
                campaign / f"status/worker-{worker}.json",
                dict(
                    state="running",
                    completed=completed,
                    case=case["id"],
                    training_seed=seed,
                    elapsed_seconds=time.monotonic() - start_all,
                ),
            )
            print(
                f"worker={worker} case={case['id']} seed={seed} completed={completed} elapsed={time.monotonic()-start_all:.1f}s",
                flush=True,
            )
    write_json(
        campaign / f"status/worker-{worker}.json",
        dict(
            state="complete",
            completed=completed,
            elapsed_seconds=time.monotonic() - start_all,
            backend=jax.default_backend(),
            jax_version=jax.__version__,
            numpy_version=np.__version__,
            direct_log_marginal_max_error=max(numerical_checks, default=0.0),
        ),
    )


def summarize(campaign: Path) -> None:
    """Report paired true-DGP EIG gains, oracle gaps and recovery intervals."""
    import numpy as np
    from experiments.shared.artifacts import file_hash, mark_complete, verify_checksums, write_json
    from experiments.shared.statistics import crossed_bootstrap_means

    settings = read(campaign / "campaign.json")
    artifacts = campaign.parents[2]
    output = artifacts / settings["output"]
    cells, results, bank_hashes = {}, {}, {}
    verified = 0
    max_error = 0.0
    for case in settings["cases"]:
        matrix = np.empty((len(case["training_seeds"]), len(settings["evaluation_seeds"])))
        for i, seed in enumerate(case["training_seeds"]):
            for j, ev in enumerate(settings["evaluation_seeds"]):
                cell = output / case["id"] / f"cells/train-{seed}/eval-{ev}"
                assert (cell / "_SUCCESS").exists(), cell
                verify_checksums(cell)
                meta = read(cell / "metadata.json")
                assert meta["policy_sha256"] == case["policies"][str(seed)]["sha256"]
                key = (case["weight"], ev)
                if key in bank_hashes:
                    assert bank_hashes[key] == meta["parameter_sha256"]
                else:
                    bank_hashes[key] = meta["parameter_sha256"]
                matrix[i, j] = meta["mean_information_gain"]
                max_error = max(max_error, meta["direct_log_marginal_max_error"])
                verified += 1
        cells[case["id"]] = matrix
    assert verified == settings["total_cells"]

    def draws(matrix):
        return crossed_bootstrap_means(matrix, num_draws=settings["bootstrap_draws"], seed=settings["bootstrap_seed"])[
            "joint"
        ]

    def interval(samples):
        return np.quantile(samples, [0.025, 0.975]).tolist()

    lines = [
        "# Exact mixture-information evaluation: wide prior",
        "",
        "Deterministic 50-step designs; ten training seeds and ten matched evaluation seeds; 4,096 trajectories per cell.",
        "Every policy is scored using the same true-mixture Bayesian belief, with ordinary (alpha=1) information increments.",
        "Parameter integration is closed form. The outer expectation uses the saved true-DGP histories. No training penalties.",
        "95% intervals use 8,192 paired bootstrap draws over training seeds and shared evaluation banks.",
        "",
    ]
    for weight in settings["weights"]:
        key = f"mixture-{weight:g}"
        nominal, oracle = cells[f"{key}/nominal"], cells[f"{key}/oracle"]
        gap, gap_draws = oracle - nominal, draws(oracle - nominal)
        gap_ci = interval(gap_draws)
        rows = {}
        for case in (c for c in settings["cases"] if c["weight"] == weight):
            matrix = cells[case["id"]]
            gain, gain_draws = matrix - nominal, draws(matrix - nominal)
            difference = oracle - matrix
            rows[case["name"]] = dict(
                mean_information_gain=float(matrix.mean()),
                ci95=interval(draws(matrix)),
                mean_gain_over_nominal=float(gain.mean()),
                gain_ci95=interval(gain_draws),
                oracle_minus_policy=float(difference.mean()),
                oracle_minus_policy_ci95=interval(draws(difference)),
                gap_recovered=float(gain.mean() / gap.mean()) if gap.mean() > 0 else None,
                gap_recovered_ci95=interval(gain_draws / gap_draws) if gap_ci[0] > 0 else None,
                per_training_seed=dict(zip(map(str, case["training_seeds"]), matrix.mean(axis=1).tolist())),
                training_seeds_with_positive_mean_gain=[
                    s for s, g in zip(case["training_seeds"], gain.mean(axis=1)) if g > 0
                ],
            )
        results[str(weight)] = dict(oracle_minus_nominal=float(gap.mean()), oracle_gap_ci95=gap_ci, policies=rows)
        lines.extend(
            [
                f"## Contamination weight {weight:g}",
                "",
                f"Oracle–nominal gap: **{gap.mean():.6f} nats**, 95% interval [{gap_ci[0]:.6f}, {gap_ci[1]:.6f}].",
                "",
                "| Policy | Mean EIG | Gain over nominal | Gain 95% interval | Oracle minus policy | Gap recovery |",
                "|---|---:|---:|---|---:|---:|",
            ]
        )
        names = ["nominal", "oracle"] + [f"sibson-alpha-{a:g}" for a in [0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.6]]
        for name in names:
            row = rows[name]
            lo, hi = row["gain_ci95"]
            recovery = f"{100*row['gap_recovered']:.2f}%" if row["gap_recovered"] is not None else "undefined"
            lines.append(
                f"| {name} | {row['mean_information_gain']:.6f} | {row['mean_gain_over_nominal']:+.6f} | [{lo:+.6f}, {hi:+.6f}] | {row['oracle_minus_policy']:.6f} | {recovery} |"
            )
        lines.append("")
    write_json(
        output / "summary.json",
        dict(
            settings=settings,
            verified_cells=verified,
            results=results,
            direct_log_marginal_max_error=max_error,
            scoring_source=read(campaign / "scoring-source-manifest.json"),
        ),
    )
    (output / "summary.md").write_text("\n".join(lines) + "\n")
    write_json(output / "campaign.json", settings)
    mark_complete(output, required=("campaign.json", "summary.json", "summary.md"))
    write_json(
        campaign / "status.json",
        dict(state="complete", verified_cells=verified, summary_sha256=file_hash(output / "summary.json")),
    )
    print("\n".join(lines), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--worker", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    if args.summarize:
        summarize(args.campaign.resolve())
    else:
        if args.worker is None or not 0 <= args.worker < args.workers:
            parser.error("provide --worker between zero and --workers minus one")
        if hasattr(os, "sched_getaffinity"):
            available = sorted(os.sched_getaffinity(0))
            cpus = available[args.worker :: args.workers]
            if cpus:
                os.sched_setaffinity(0, cpus)
        evaluate_worker(args.campaign.resolve(), args.worker, args.workers)


if __name__ == "__main__":
    main()
