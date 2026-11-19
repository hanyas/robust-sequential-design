"""Audit saved trajectories using terminal true-mixture information in float64."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.special import logsumexp

from experiments.shared.artifacts import file_hash
from experiments.shared.artifacts import mark_complete
from experiments.shared.artifacts import verify_checksums
from experiments.shared.artifacts import write_json

FAMILIES = ("nominal", "sibson-alpha-0.9", "sibson-alpha-0.8", "oracle")
METRICS = ("mean_U", "lower_5pct_U", "mean_i", "mean_spce", "mean_spce_error")


def terminal_information(design, response, parameters, *, log_weights, means, covariances):
    """Integrate a Gaussian-mixture prior over a complete regression history.

    Args:
        design: np.ndarray
            Noise-whitened regressors, shape (N, T, P).
        response: np.ndarray
            Noise-whitened responses, shape (N, T).
        parameters: np.ndarray
            Generating parameters, shape (N, P).
        log_weights: np.ndarray
            Prior component log weights, shape (C,). Normalized internally.
        means: np.ndarray
            Prior means, shape (C, P).
        covariances: np.ndarray
            Positive-definite prior covariances, shape (C, P, P).

    Returns:
        dict[str, np.ndarray]
            Per-history terminal KL ``U``, pointwise information ``i``, and
            ``log_z`` for exp(theta' X' y - theta' X' X theta / 2).

    The likelihood is independent of component membership given theta, so
    the joint posterior/prior KL for (component, theta) equals the marginal
    KL for theta, including when components overlap. Computing that joint
    KL avoids subtracting large uncentered quadratic forms. This is terminal
    information, not a sum of posterior-to-previous-posterior increments.
    """
    design, response, parameters, log_weights, means, covariances = (
        np.asarray(x, dtype=np.float64) for x in (design, response, parameters, log_weights, means, covariances)
    )
    if design.ndim != 3 or response.shape != design.shape[:2] or parameters.shape != design.shape[::2]:
        raise ValueError("incompatible regression and parameter shapes")
    count, _, dimension = design.shape
    components = log_weights.size
    if log_weights.shape != (components,) or means.shape != (components, dimension):
        raise ValueError("incompatible mixture weights or means")
    if covariances.shape != (components, dimension, dimension):
        raise ValueError("incompatible mixture covariances")
    log_weights = log_weights - logsumexp(log_weights)
    if not np.isfinite(log_weights).any():
        raise ValueError("at least one mixture weight must be positive")
    identity = np.broadcast_to(np.eye(dimension), (count, dimension, dimension))
    component_evidence, gaussian_kl = [], []
    for mean, covariance in zip(means, covariances, strict=True):
        x = design @ np.linalg.cholesky(covariance)
        y = response - design @ mean
        precision = identity + x.swapaxes(-1, -2) @ x
        chol = np.linalg.cholesky(precision)
        rhs = np.einsum("ntp,nt->np", x, y)[..., None]
        fitted = np.linalg.solve(chol.swapaxes(-1, -2), np.linalg.solve(chol, rhs))[..., 0]
        inverse_chol = np.linalg.solve(chol, identity)
        trace_covariance = np.sum(inverse_chol**2, axis=(1, 2))
        logdet_precision = 2 * np.log(np.diagonal(chol, axis1=-2, axis2=-1)).sum(axis=1)
        residual = y - np.einsum("ntp,np->nt", x, fitted)
        displacement = np.sum(fitted**2, axis=1)
        component_evidence.append(-0.5 * (logdet_precision + np.sum(residual**2, axis=1) + displacement))
        gaussian_kl.append(0.5 * (trace_covariance + displacement - dimension + logdet_precision))
    evidence = np.stack(component_evidence, axis=1)
    log_marginal = logsumexp(evidence + log_weights, axis=1)
    posterior_weights = np.exp(evidence + log_weights - log_marginal[:, None])
    information = np.sum(posterior_weights * (np.stack(gaussian_kl, axis=1) + evidence - log_marginal[:, None]), axis=1)
    true_residual = response - np.einsum("ntp,np->nt", design, parameters)
    return {
        "U": information,
        "i": -0.5 * np.sum(true_residual**2, axis=1) - log_marginal,
        "log_z": log_marginal + 0.5 * np.sum(response**2, axis=1),
    }


def lower_tail_bank_resamples(values, bank_counts, *, fraction=0.05):
    """Recompute empirical lower-tail means for resampled equal-sized banks.

    Args:
        values: np.ndarray
            One actor's scores, shape (evaluation banks, trajectories).
        bank_counts: np.ndarray
            Integer multiplicities, shape (bootstrap draws, evaluation banks).
            Each row must sum to the original number of banks.
        fraction: float
            Tail fraction in (0, 1], with floor(fraction * total count) >= 1.

    Returns:
        np.ndarray
            Exact tail mean for each bank-resampling draw. Prefix counts and
            sums allow one sort per actor; duplicated banks and partial mass
            at the cutoff are retained exactly.
    """
    values = np.asarray(values, dtype=np.float64)
    counts = np.asarray(bank_counts)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("scores must be a finite bank-by-trajectory matrix")
    banks, trajectories = values.shape
    if counts.ndim != 2 or counts.shape[1] != banks or not np.issubdtype(counts.dtype, np.integer):
        raise ValueError("bank counts must be an integer draw-by-bank matrix")
    if np.any(counts < 0) or np.any(counts.sum(axis=1) != banks):
        raise ValueError("each draw must resample the same number of banks")
    tail_count = int(np.floor(fraction * values.size))
    if not 0 < fraction <= 1 or tail_count < 1:
        raise ValueError("the requested tail must contain at least one trajectory")
    order = np.argsort(values, axis=None)
    sorted_values = values.ravel()[order]
    membership = (order[:, None] // trajectories == np.arange(banks)).astype(np.int32)
    prefix_counts = np.vstack((np.zeros((1, banks), dtype=np.int32), np.cumsum(membership, axis=0)))
    prefix_sums = np.vstack((np.zeros((1, banks)), np.cumsum(membership * sorted_values[:, None], axis=0)))
    lower, upper = np.zeros(len(counts), dtype=np.int64), np.full(len(counts), values.size, dtype=np.int64)
    while np.any(upper - lower > 1):
        middle = (lower + upper) // 2
        below = np.sum(prefix_counts[middle] * counts, axis=1) < tail_count
        lower = np.where(below, middle, lower)
        upper = np.where(below, upper, middle)
    cutoff = upper - 1
    included = np.sum(prefix_counts[cutoff] * counts, axis=1)
    total = np.sum(prefix_sums[cutoff] * counts, axis=1)
    return (total + (tail_count - included) * sorted_values[cutoff]) / tail_count


def regression_histories(likelihood, observations, designs):
    """Extract the parameter-dependent velocity likelihood in float64."""
    observations, designs = np.asarray(observations, dtype=np.float64), np.asarray(designs, dtype=np.float64)
    sigma = np.sqrt(likelihood.step_size) * likelihood.noise_scale + likelihood.jitter_scale
    features = np.stack((-np.sin(observations[:, :-1, 0]), -observations[:, :-1, 1], designs[..., 0]), axis=-1)
    return likelihood.step_size * features / sigma, np.diff(observations[..., 1], axis=1) / sigma


def check_integration(likelihood, observations, designs, parameters, mixture, scores):
    """Check extreme histories against QR evidence and direct posterior moments."""
    from experiments.studies.linear_prior_contamination.evaluate_information import direct_log_marginals

    indices = np.unique([0, np.argmax(scores["U"]), np.argmax(np.abs(observations).max(axis=(1, 2)))])
    obs, des, theta = observations[indices].astype(np.float64), designs[indices].astype(np.float64), parameters[indices]
    x, y = regression_histories(likelihood, obs, des)
    prior_logs = mixture["log_weights"]
    log_marginal = logsumexp(
        direct_log_marginals(likelihood, obs, des, mixture["means"], mixture["covariances"]) + prior_logs, axis=1
    )
    position_residual = obs[:, 1:, 0] - obs[:, :-1, 0] - likelihood.step_size * obs[:, :-1, 1]
    sigma = np.sqrt(likelihood.step_size) * likelihood.noise_scale + likelihood.jitter_scale
    constant = -0.5 * np.sum((position_residual / likelihood.jitter_scale) ** 2, axis=1)
    constant -= des.shape[1] * np.log(2 * np.pi * sigma * likelihood.jitter_scale)
    qr_z = log_marginal - constant + 0.5 * np.sum(y**2, axis=1)
    qr_i = -0.5 * np.sum((y - np.einsum("ntp,np->nt", x, theta)) ** 2, axis=1) + constant - log_marginal
    # Independent uncentered posterior-moment formula from the audit document.
    a = np.einsum("ntp,nt->np", x, y)
    A = x.swapaxes(-1, -2) @ x
    expected_log_likelihood, component_logs = [], []
    for mean, covariance in zip(mixture["means"], mixture["covariances"], strict=True):
        prior_precision = np.linalg.solve(covariance, np.eye(x.shape[-1]))
        precision = prior_precision + A
        P = np.linalg.solve(precision, np.broadcast_to(np.eye(x.shape[-1]), precision.shape))
        h = a + prior_precision @ mean
        mu = np.linalg.solve(precision, h[..., None])[..., 0]
        M = P + mu[..., :, None] * mu[..., None, :]
        expected_log_likelihood.append(np.sum(a * mu, axis=1) - 0.5 * np.einsum("npq,nqp->n", A, M))
        component_logs.append(
            -0.5 * (np.linalg.slogdet(covariance)[1] + np.linalg.slogdet(precision)[1])
            - 0.5 * mean @ prior_precision @ mean
            + 0.5 * np.sum(h * mu, axis=1)
        )
    component_logs = np.stack(component_logs, axis=1)
    direct_z = logsumexp(component_logs + prior_logs, axis=1)
    probabilities = np.exp(component_logs + prior_logs - direct_z[:, None])
    direct_U = np.sum(probabilities * np.stack(expected_log_likelihood, axis=1), axis=1) - direct_z
    errors = {}
    for name, actual, expected in (
        ("QR_log_z", scores["log_z"][indices], qr_z),
        ("QR_i", scores["i"][indices], qr_i),
        ("moment_U", scores["U"][indices], direct_U),
    ):
        np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=1e-8, err_msg=name)
        errors[name] = float(np.max(np.abs(actual - expected)))
    return errors


def audit(campaign: Path, output: Path):
    """Score the prescribed matched cohort and save paired bootstrap summaries."""
    import jax

    from robayesed.envs.models.linear import LinearLikelihood

    jax.config.update("jax_enable_x64", True)
    settings = json.loads(campaign.read_text())
    artifacts = campaign.parents[3]
    selected = {case["name"]: case for case in settings["cases"] if case["weight"] == 0.25 and case["name"] in FAMILIES}
    # Campaign plans have null checkpoint hashes for actors still training at
    # submission. Completed case manifests record the policies actually used.
    case_hashes = {}
    for family, planned in selected.items():
        directory = artifacts / planned["output"]
        verify_checksums(directory)
        completed = json.loads((directory / "case.json").read_text())
        assert all(completed[key] == value for key, value in planned.items() if key != "policies")
        for seed, policy in planned["policies"].items():
            assert completed["policies"][seed]["directory"] == policy["directory"]
            if policy["sha256"] is not None:
                assert completed["policies"][seed]["sha256"] == policy["sha256"]
        selected[family] = completed
        case_hashes[family] = file_hash(directory / "case.json")
    training_seeds = selected["nominal"]["training_seeds"]
    evaluation_seeds = settings["evaluation_seeds"]
    assert len(training_seeds) == 25 and evaluation_seeds == list(range(1337, 1347))
    assert all(selected[name]["training_seeds"] == training_seeds for name in FAMILIES)
    assert settings["num_trajectories"] == 4096 and settings["evaluation_horizon"] == 50
    assert settings["stochastic"] is False and settings["bootstrap_draws"] == 8192
    assert settings["num_spce_samples"] == 262144
    mixture = dict(
        log_weights=np.log([0.75, 0.25]),
        means=np.asarray([settings["nominal_mean"], settings["contamination_mean"]]),
        covariances=np.asarray(
            [np.diag(np.asarray(s) ** 2) for s in (settings["nominal_std"], settings["contamination_std"])]
        ),
    )
    likelihood = LinearLikelihood()
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(
        campaign=str(campaign.resolve()),
        campaign_sha256=file_hash(campaign),
        case_sha256=case_hashes,
        audit_source_sha256=file_hash(Path(__file__)),
        likelihood_source_sha256=file_hash(Path(__file__).resolve().parents[3] / "robayesed/envs/models/linear.py"),
        families=FAMILIES,
        training_seeds=training_seeds,
        evaluation_seeds=evaluation_seeds,
        trajectories_per_cell=4096,
        horizon=50,
        contamination_weight=0.25,
        nominal_mean=settings["nominal_mean"],
        nominal_std=settings["nominal_std"],
        contamination_mean=settings["contamination_mean"],
        contamination_std=settings["contamination_std"],
        likelihood=likelihood._asdict(),
        scoring_dtype="float64",
        bootstrap_draws=settings["bootstrap_draws"],
        bootstrap_seed=settings["bootstrap_seed"],
        component_labels="Reconstructed as theta[2] < 0, matching the existing diagnostic; 0=nominal, 1=contaminant.",
        trajectory_schema="Each NPZ contains a structured table; trajectory_id indexes the original evaluation bank.",
        log_z_convention="Integral of exp(theta' X' y - theta' X' X theta / 2), omitting parameter-independent factors.",
        bootstrap="Shared resampling of 25 actors and 10 banks; each actor's empirical 5% tail recomputed per draw.",
    )
    write_json(output / "manifest.json", manifest)
    rng = np.random.default_rng(settings["bootstrap_seed"])
    draws = settings["bootstrap_draws"]
    row_indices = rng.integers(25, size=(draws, 25))
    bank_indices = rng.integers(10, size=(draws, 10))
    bank_counts = (bank_indices[:, :, None] == np.arange(10)).sum(axis=1)
    np.savez_compressed(output / "bootstrap_plan.npz", training_indices=row_indices, evaluation_indices=bank_indices)
    table_dtype = np.dtype(
        [
            ("family", "U16"),
            ("alpha", "f8"),
            ("training_seed", "i4"),
            ("evaluation_seed", "i4"),
            ("trajectory_id", "i4"),
            ("theta", "f8", (3,)),
            ("component", "u1"),
        ]
        + [(name, "f8") for name in ("U", "i", "spce", "spce_error", "log_z")]
    )
    actor_rows, source_cells, results, bootstrap = [], [], {}, {}
    bank_hashes = {}
    start = time.monotonic()
    for family in FAMILIES:
        case = selected[family]
        family_dir = output / "trajectories" / family
        family_dir.mkdir(parents=True)
        actor_stats = np.empty((25, len(METRICS)))
        actor_bootstrap = np.empty((draws, 25, len(METRICS)))
        all_errors, component_means, numerical = [], [], []
        minimum, negative_8, negative_6 = np.inf, 0, 0
        for row, seed in enumerate(training_seeds):
            table = np.empty((10, 4096), dtype=table_dtype)
            table["family"], table["alpha"], table["training_seed"] = family, case["alpha"], seed
            table["trajectory_id"] = np.arange(4096)
            for column, evaluation_seed in enumerate(evaluation_seeds):
                source = artifacts / case["output"] / f"cells/train-{seed}/eval-{evaluation_seed}"
                assert (source / "_SUCCESS").is_file() and (source / "checksums.json").is_file(), source
                verify_checksums(source)
                metadata = json.loads((source / "metadata.json").read_text())
                assert metadata["policy_sha256"] == case["policies"][str(seed)]["sha256"]
                assert metadata["training_seed"] == seed and metadata["evaluation_seed"] == evaluation_seed
                assert metadata["contamination_weight"] == 0.25
                assert metadata["contamination_mean"] == settings["contamination_mean"]
                assert metadata["contamination_std"] == settings["contamination_std"]
                assert metadata["num_time_steps"] == 50 and metadata["stochastic"] is False
                assert metadata["num_spce_samples"] == 262144
                assert metadata["slew_rate"] == metadata["entropy_bonus"] == 0
                with np.load(source / "metrics.npz") as data:
                    obs, des, theta, spce = (
                        data[key] for key in ("observations", "designs", "true_parameters", "spce")
                    )
                assert obs.shape == (4096, 51, 2) and des.shape == (4096, 50, 1) and theta.shape == (4096, 3)
                parameter_hash = hashlib.sha256(theta.tobytes()).hexdigest()
                assert parameter_hash == metadata["parameter_sha256"]
                hashes = (parameter_hash, metadata["contrast_sha256"])
                assert bank_hashes.setdefault(evaluation_seed, hashes) == hashes
                x, y = regression_histories(likelihood, obs, des)
                scores = terminal_information(x, y, theta, **mixture)
                assert all(np.isfinite(value).all() for value in scores.values()) and np.isfinite(spce).all()
                numerical.append(check_integration(likelihood, obs, des, theta, mixture, scores))
                table["evaluation_seed"][column] = evaluation_seed
                table["theta"][column], table["component"][column] = theta, theta[:, 2] < 0
                table["spce"][column], table["spce_error"][column] = spce, scores["i"] - spce
                for name, value in scores.items():
                    table[name][column] = value
                source_cells.append(
                    dict(path=str(source.relative_to(artifacts)), checksums_sha256=file_hash(source / "checksums.json"))
                )
            np.savez_compressed(family_dir / f"train-{seed}.npz", table=table.ravel())
            U = table["U"].copy()
            tail = np.partition(U.ravel(), 2047)[:2048].mean()
            bank_means = np.stack([table[key].mean(axis=1) for key in ("U", "i", "spce", "spce_error")], axis=1)
            actor_stats[row] = [bank_means[:, 0].mean(), tail, *bank_means[:, 1:].mean(axis=0)]
            actor_bootstrap[:, row, [0, 2, 3, 4]] = bank_counts @ bank_means / 10
            actor_bootstrap[:, row, 1] = lower_tail_bank_resamples(U, bank_counts)
            # Independently check several real bank draws, including repeated banks.
            for draw in (0, 17, 128):
                sample = U[bank_indices[draw]].ravel()
                expected = np.partition(sample, 2047)[:2048].mean()
                np.testing.assert_allclose(actor_bootstrap[draw, row, 1], expected, atol=1e-12, rtol=1e-12)
            actor_rows.append(
                dict(
                    family=family,
                    alpha=case["alpha"],
                    training_seed=seed,
                    **dict(zip(METRICS, actor_stats[row], strict=True)),
                )
            )
            all_errors.append(table["spce_error"].ravel())
            component_means.append([table["U"][table["component"] == k].mean() for k in (0, 1)])
            minimum = min(minimum, U.min())
            negative_8 += int(np.sum(U < -1e-8))
            negative_6 += int(np.sum(U < -1e-6))
            print(
                f"{family} {row + 1}/25: mean U={actor_stats[row, 0]:.6f}, tail={tail:.6f}; elapsed={time.monotonic() - start:.1f}s",
                flush=True,
            )
        family_bootstrap = actor_bootstrap[np.arange(draws)[:, None], row_indices].mean(axis=1)
        bootstrap[family] = family_bootstrap
        errors = np.concatenate(all_errors)
        identity_draws = family_bootstrap[:, 0] - family_bootstrap[:, 2]
        results[family] = dict(
            **dict(zip(METRICS, actor_stats.mean(axis=0).tolist(), strict=True)),
            intervals={
                name: np.quantile(family_bootstrap[:, i], [0.025, 0.975]).tolist() for i, name in enumerate(METRICS)
            },
            minimum_U=float(minimum),
            below_minus_1e_8=dict(count=negative_8, fraction=negative_8 / errors.size),
            below_minus_1e_6=dict(count=negative_6, fraction=negative_6 / errors.size),
            mean_U_minus_i=float(actor_stats[:, 0].mean() - actor_stats[:, 2].mean()),
            mean_U_minus_i_interval=np.quantile(identity_draws, [0.025, 0.975]).tolist(),
            spce_error_quantiles=dict(
                zip(("q05", "median", "q95"), np.quantile(errors, [0.05, 0.5, 0.95]).tolist(), strict=True)
            ),
            component_conditional_mean_U=np.mean(component_means, axis=0).tolist(),
            integration_max_absolute_errors={key: max(item[key] for item in numerical) for key in numerical[0]},
            actor_statistics=actor_stats.tolist(),
        )
    comparisons = {}
    for family in FAMILIES[1:3]:
        differences = np.asarray(results[family]["actor_statistics"]) - np.asarray(
            results["nominal"]["actor_statistics"]
        )
        comparison_draws = bootstrap[family] - bootstrap["nominal"]
        comparisons[family] = {
            metric: dict(
                mean=float(differences[:, column].mean()),
                interval=np.quantile(comparison_draws[:, column], [0.025, 0.975]).tolist(),
                positive_training_seeds=int(np.sum(differences[:, column] > 0)),
            )
            for column, metric in enumerate(METRICS)
        }
    with (output / "actors.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(actor_rows[0]))
        writer.writeheader()
        writer.writerows(actor_rows)
    np.savez_compressed(output / "bootstrap_statistics.npz", metrics=np.asarray(METRICS), **bootstrap)
    write_json(output / "source_cells.json", source_cells)
    summary = dict(families=results, comparisons=comparisons, elapsed_seconds=time.monotonic() - start)
    write_json(output / "summary.json", summary)
    mark_complete(
        output,
        required=(
            "manifest.json",
            "actors.csv",
            "bootstrap_plan.npz",
            "bootstrap_statistics.npz",
            "source_cells.json",
            "summary.json",
        )
        + tuple(str(path.relative_to(output)) for path in sorted((output / "trajectories").rglob("*.npz"))),
    )
    print(json.dumps(comparisons, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True, help="Existing evaluation campaign.json")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the separate offline audit")
    args = parser.parse_args()
    audit(args.campaign.resolve(), args.output.resolve())
