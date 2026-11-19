"""Controlled prior-contamination sensitivity of relative optimal scores."""

from __future__ import annotations

import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.integrate import quad_vec
from scipy.special import roots_hermitenorm

from experiments.shared.artifacts import file_hash
from experiments.shared.artifacts import mark_complete
from experiments.shared.artifacts import write_json

ALPHAS = np.array([0.9, 0.8])


@lru_cache(maxsize=None)
def normal_quadrature(order):
    """Return standard-normal Gaussian quadrature nodes and probability weights."""
    if order < 2 or order % 2:
        raise ValueError("quadrature order must be a positive even integer")
    nodes, weights = roots_hermitenorm(order)
    # Zero weights arise only from float64 underflow in the far Gaussian tail.
    retained = weights > 0
    return nodes[retained], weights[retained] / np.sqrt(2 * np.pi)


def score_values(integrals, alphas=ALPHAS):
    """Convert KL and power integrals to Renyi divergences and relative scores.

    Args:
        integrals: np.ndarray
            Last axis contains KL followed by the power integral for each alpha.
        alphas: np.ndarray
            Orders strictly between zero and one.

    Returns:
        dict[str, np.ndarray]
            KL, Renyi divergence, unnormalized score change, and normalized
            score change. Values are not clipped to theoretical bounds.
    """
    integrals, alphas = np.asarray(integrals), np.asarray(alphas)
    log_integrals = np.log(integrals[..., 1:])
    normalized = -np.expm1(log_integrals / alphas)
    return dict(
        kl=integrals[..., 0],
        renyi=log_integrals / (alphas - 1),
        score=normalized / (1 - alphas),
        normalized=normalized,
    )


def gaussian_mixture_integrals(distance, *, variance_ratio, shift_std, weight, order, alphas=ALPHAS):
    """Integrate the Gaussian-mixture log ratio and Renyi power integrands.

    Args:
        distance: float
            Nonnegative shift in the third parameter's mean.
        variance_ratio: float
            Contaminant-to-nominal variance ratio in the first coordinate.
        shift_std: float
            Shared standard deviation in the shifted third coordinate.
        weight: float
            Contamination weight in [0, 1].
        order: int
            Even Gauss-Hermite order per coordinate.
        alphas: np.ndarray
            Renyi orders strictly between zero and one.

    Returns:
        np.ndarray
            KL followed by the power integral for each alpha. The identical
            second-coordinate factor cancels. Integration is over independent
            standard normals within each mixture component; symmetry halves
            the first-coordinate rule. No random samples are used.
    """
    if variance_ratio <= 0 or shift_std <= 0 or distance < 0 or not 0 <= weight <= 1:
        raise ValueError("invalid Gaussian-mixture settings")
    alphas = np.asarray(alphas, dtype=np.float64)
    if np.any((alphas <= 0) | (alphas >= 1)):
        raise ValueError("alpha must lie strictly between zero and one")
    nodes, weights = normal_quadrature(order)
    positive = nodes > 0
    first = nodes[positive, None] ** 2
    # At zero shift the third-coordinate integral is identically one.
    third = nodes[None, :] if distance else np.zeros((1, 1))
    third_weights = weights[None, :] if distance else np.ones((1, 1))
    quadrature_weights = 2 * weights[positive, None] * third_weights
    delta = distance / shift_std
    log_nominal = np.log1p(-weight) if weight < 1 else -np.inf
    log_contaminant = np.log(weight) if weight > 0 else -np.inf
    result = np.zeros(1 + len(alphas))
    for probability, coefficient, offset in (
        (1 - weight, 1 - 1 / variance_ratio, -0.5 * delta**2),
        (weight, variance_ratio - 1, 0.5 * delta**2),
    ):
        if probability == 0:
            continue
        log_density_ratio = -0.5 * np.log(variance_ratio) + 0.5 * coefficient * first - delta * third + offset
        log_mixture_ratio = np.logaddexp(log_nominal, log_contaminant + log_density_ratio)
        result[0] += probability * np.sum(quadrature_weights * log_mixture_ratio)
        for column, alpha in enumerate(alphas, start=1):
            result[column] += probability * np.sum(quadrature_weights * np.exp(-(1 - alpha) * log_mixture_ratio))
    return result


def adaptive_reference(distance, *, variance_ratio, shift_std, weight, alphas=ALPHAS):
    """Cross-check Gaussian quadrature with adaptive integration of log densities.

    Returns:
        tuple[np.ndarray, dict[str, float]]
            KL and power integrals, plus adaptive integrator error estimates.
            The standard-normal integration domain is [-12, 12] per active
            coordinate. Gaussian tail bounds are reported separately.
    """
    delta = distance / shift_std
    probabilities = np.array([1 - weight, weight])
    first_stds = np.array([1.0, np.sqrt(variance_ratio)])
    third_means = np.array([0.0, -delta])
    maximum_inner_error = 0.0

    def integrand(z1, z3):
        first, third = first_stds * z1, third_means + z3
        log_p0 = -np.log(2 * np.pi) - 0.5 * (first**2 + third**2)
        log_pc = -np.log(2 * np.pi) - 0.5 * np.log(variance_ratio)
        log_pc = log_pc - 0.5 * (first**2 / variance_ratio + (third + delta) ** 2)
        log_q = np.logaddexp(np.log1p(-weight) + log_p0, np.log(weight) + log_pc)
        log_ratio = log_q - log_p0
        values = np.r_[probabilities @ log_ratio, probabilities @ np.exp(-log_ratio[:, None] * (1 - alphas))]
        return 2 * np.exp(-0.5 * z1**2) / np.sqrt(2 * np.pi) * values

    def inner(z3):
        nonlocal maximum_inner_error
        value, error = quad_vec(lambda z1: integrand(z1, z3), 0, 12, epsabs=2e-11, epsrel=2e-12)
        maximum_inner_error = max(maximum_inner_error, float(error))
        return value * np.exp(-0.5 * z3**2) / np.sqrt(2 * np.pi)

    if distance == 0:
        value, error = quad_vec(lambda z1: integrand(z1, 0), 0, 12, epsabs=2e-11, epsrel=2e-12)
    else:
        value, error = quad_vec(inner, -12, 12, epsabs=2e-11, epsrel=2e-12)
    return value, dict(outer_error_estimate=float(error), maximum_inner_error_estimate=maximum_inner_error)


def converged_grid(grid, **geometry):
    """Refine each grid point until two successive score refinements agree."""
    values = np.empty((len(grid), 3))
    orders = np.zeros(len(grid), dtype=int)
    changes = np.full((len(grid), 7), np.inf)
    previous = [None] * len(grid)
    streak = np.zeros(len(grid), dtype=int)
    for order in (64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384):
        active = np.flatnonzero(orders == 0)
        if not len(active):
            break
        print(f"Quadrature order {order}: refining {len(active)} distances", flush=True)
        for index in active:
            value = gaussian_mixture_integrals(grid[index], order=order, **geometry)
            scores = score_values(value)
            vector = np.r_[scores["kl"], scores["renyi"], scores["score"], scores["normalized"]]
            if previous[index] is not None:
                changes[index] = np.abs(vector - previous[index])
                streak[index] = streak[index] + 1 if np.all(changes[index] < 1e-9) else 0
                if streak[index] >= 2:
                    orders[index] = order
            previous[index] = vector
            values[index] = value
    if np.any(orders == 0):
        raise RuntimeError(f"quadrature did not converge at distances {grid[orders == 0]}")
    return values, orders, changes


def make_figures(output, grid, scores):
    """Plot unbounded log-score growth and bounded normalized alpha scores."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    current = int(np.flatnonzero(np.isclose(grid, 6))[0])
    fig, ax = plt.subplots(figsize=(9.5, 5.6), layout="constrained")
    ax.plot(grid, scores["kl"], color="#315c93", linewidth=2.3)
    ax.axvline(6, color="#555555", linestyle="--", label="Current sequential contamination: d = 6")
    ax.scatter([6], [scores["kl"][current]], color="#b54f32", s=45, zorder=3)
    ax.set(
        xlabel="Contaminant mean shift d",
        ylabel="Logarithmic-score sensitivity (nats)",
        xlim=(0, 18),
        ylim=(0, float(scores["kl"].max()) * 1.05),
    )
    ax.set_title("Relative logarithmic score: sensitivity grows with contamination distance")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.2)
    for extension in ("png", "svg"):
        fig.savefig(output / f"logarithmic-score-sensitivity.{extension}", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.5, 5.6), layout="constrained")
    for column, (alpha, color) in enumerate(zip(ALPHAS, ("#315c93", "#bd5639"), strict=True)):
        ax.plot(grid, scores["normalized"][:, column], color=color, linewidth=2.3, label=f"α = {alpha}")
    ax.axvline(6, color="#777777", linestyle=":", label="Current sequential contamination: d = 6")
    ax.axhline(0.25, color="#444444", linestyle="--", linewidth=1.2, label="Separated-component limit: w = 0.25")
    ax.set(
        xlabel="Contaminant mean shift d",
        ylabel="Normalized relative α-score sensitivity",
        xlim=(0, 18),
        ylim=(0, 0.28),
    )
    ax.set_title("Relative α-scores: sensitivity saturates at the contamination weight")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.2)
    for extension in ("png", "svg"):
        fig.savefig(output / f"normalized-alpha-score-sensitivity.{extension}", dpi=180)
    plt.close(fig)


def evaluate(campaign: Path, output: Path):
    """Evaluate the prescribed distance grid with recorded convergence checks."""
    settings = json.loads(campaign.read_text())
    nominal_std = np.asarray(settings["nominal_std"])
    contaminant_std = np.asarray(settings["contamination_std"])
    np.testing.assert_array_equal(nominal_std[1:], contaminant_std[1:])
    np.testing.assert_array_equal(settings["nominal_mean"][:2], settings["contamination_mean"][:2])
    assert settings["nominal_mean"][2] - settings["contamination_mean"][2] == 6
    geometry = dict(variance_ratio=(contaminant_std[0] / nominal_std[0]) ** 2, shift_std=nominal_std[2], weight=0.25)
    grid = np.linspace(0, 18, 181)
    integrals, orders, changes = converged_grid(grid, **geometry)
    scores = score_values(integrals)
    reference_checks = []
    for distance in (0, 0.1, 1, 3, 6, 12, 18):
        print(f"Independent adaptive integration: d = {distance}", flush=True)
        reference, errors = adaptive_reference(distance, **geometry)
        index = int(np.flatnonzero(np.isclose(grid, distance))[0])
        converted = score_values(reference)
        differences = {key: np.asarray(scores[key][index] - converted[key]).tolist() for key in scores}
        for key in scores:
            np.testing.assert_allclose(scores[key][index], converted[key], rtol=0, atol=2e-8)
        reference_checks.append(dict(distance=distance, differences=differences, **errors))
    tolerance = 1e-10
    violations = dict(
        negative_KL=int(np.sum(scores["kl"] < -tolerance)),
        negative_Renyi=int(np.sum(scores["renyi"] < -tolerance)),
        negative_score=int(np.sum(scores["score"] < -tolerance)),
        score_above_global_bound=int(np.sum(scores["score"] > 1 / (1 - ALPHAS) + tolerance)),
        normalized_below_zero=int(np.sum(scores["normalized"] < -tolerance)),
        normalized_above_one=int(np.sum(scores["normalized"] > 1 + tolerance)),
        normalized_above_mixture_weight=int(np.sum(scores["normalized"] > 0.25 + tolerance)),
    )
    # The separated log-score expression is a lower bound: the omitted term
    # is the nonnegative conditional entropy of mixture membership.
    w = geometry["weight"]
    binary_entropy = -w * np.log(w) - (1 - w) * np.log1p(-w)
    component_kl = 0.5 * (
        geometry["variance_ratio"] - 1 - np.log(geometry["variance_ratio"]) + (grid / geometry["shift_std"]) ** 2
    )
    separated_log_score = w * component_kl - binary_entropy
    conditional_entropy = scores["kl"] - separated_log_score
    assert np.all(conditional_entropy >= -tolerance) and np.all(conditional_entropy <= binary_entropy + tolerance)
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(
        source_campaign=str(campaign),
        source_campaign_sha256=file_hash(campaign),
        script_sha256=file_hash(Path(__file__)),
        nominal_mean=settings["nominal_mean"],
        nominal_std=settings["nominal_std"],
        contamination_std=settings["contamination_std"],
        contaminant_mean="Nominal mean with third coordinate reduced by d.",
        contamination_weight=w,
        alphas=ALPHAS.tolist(),
        current_experiment_distance=6,
        geometry=geometry,
        dtype="float64",
        method="Adaptive-order tensor Gauss-Hermite, independently checked by adaptive integration.",
        monte_carlo_samples=0,
        order_selection="Two successive refinements change all divergences and scores by less than 1e-9.",
        adaptive_reference_domain="[-12,12] in each active standard-normal coordinate; first coordinate integrated symmetrically.",
    )
    write_json(output / "manifest.json", manifest)
    np.savez_compressed(
        output / "scores.npz",
        distance=grid,
        alphas=ALPHAS,
        integrals=integrals,
        quadrature_order=orders,
        last_refinement_changes=changes,
        **scores,
    )
    columns = np.column_stack((grid, scores["kl"], scores["renyi"], scores["score"], scores["normalized"], orders))
    np.savetxt(
        output / "scores.csv",
        columns,
        delimiter=",",
        comments="",
        header="distance,KL,Renyi_0.9,Renyi_0.8,S_0.9,S_0.8,normalized_0.9,normalized_0.8,quadrature_order",
        fmt="%.17g",
    )
    validation = dict(
        reference_checks=reference_checks,
        violations=violations,
        tolerance=tolerance,
        maximum_last_refinement_changes=changes.max(axis=0).tolist(),
        refinement_columns=["KL", "Renyi_0.9", "Renyi_0.8", "S_0.9", "S_0.8", "normalized_0.9", "normalized_0.8"],
        minimum_KL=float(scores["kl"].min()),
        minimum_Renyi=scores["renyi"].min(axis=0).tolist(),
        min_normalized=scores["normalized"].min(axis=0).tolist(),
        max_normalized=scores["normalized"].max(axis=0).tolist(),
        terminal_normalized=scores["normalized"][-1].tolist(),
        terminal_deviation_from_weight=(scores["normalized"][-1] - w).tolist(),
        terminal_renyi_limit=-ALPHAS / (1 - ALPHAS) * np.log1p(-w),
        minimum_log_score_increment=float(np.diff(scores["kl"]).min()),
        conditional_component_entropy_range=[float(conditional_entropy.min()), float(conditional_entropy.max())],
    )
    validation["terminal_renyi_limit"] = validation["terminal_renyi_limit"].tolist()
    write_json(output / "validation.json", validation)
    make_figures(output, grid, scores)
    (output / "evaluation_source.py").write_bytes(Path(__file__).read_bytes())
    mark_complete(output, required=tuple(path.name for path in sorted(output.iterdir()) if path.is_file()))
    print(json.dumps(validation, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.campaign.resolve(), args.output.resolve())
