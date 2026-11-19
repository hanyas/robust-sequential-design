"""Gaussian-mixture score and report sensitivity on the configured theta grid."""

import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr

CONFIG = json.loads(Path(__file__).with_name("config.json").read_text())


def normal_logpdf(theta, mean=0.0, std=1.0):
    """Normal log density.

    Args:
        theta
            Evaluation points.
        mean
            Mean.
        std
            Standard deviation.

    Returns:
        np.ndarray
            Log density at ``theta``.
    """
    return -0.5 * ((theta - mean) / std) ** 2 - np.log(std) - 0.5 * np.log(2 * np.pi)


def mixture_logpdf(theta, weight, mean, std):
    """Log density of a standard normal contaminated by a normal component.

    Args:
        theta
            Evaluation points.
        weight
            Contamination weight.
        mean
            Contaminant mean.
        std
            Contaminant standard deviation.

    Returns:
        np.ndarray
            Mixture log density at ``theta``.
    """
    baseline = normal_logpdf(theta)
    if weight == 0:
        return baseline
    return np.logaddexp(np.log1p(-weight) + baseline, np.log(weight) + normal_logpdf(theta, mean, std))


def evaluate(theta, weight, mean, std, alphas):
    """Optimal score values and report displacements for one contaminated belief.

    Args:
        theta
            Integration grid.
        weight
            Contamination weight.
        mean
            Contaminant mean.
        std
            Contaminant standard deviation.
        alphas
            Robustness parameters in (0, 1).

    Returns:
        tuple[np.ndarray, np.ndarray, float]
            Score values and total-variation distances of the optimal reports from the nominal belief,
            logarithmic first and then one per alpha, and the largest density-mass error.
    """
    log_b = normal_logpdf(theta)
    log_q = mixture_logpdf(theta, weight, mean, std)
    b, q = np.exp(log_b), np.exp(log_q)
    score = [float(np.trapezoid(q * (log_q - log_b), theta))]
    tv = [float(0.5 * np.trapezoid(abs(q - b), theta))]
    masses = [float(np.trapezoid(b, theta)), float(np.trapezoid(q, theta))]
    for alpha in alphas:
        kernel = alpha * log_q + (1 - alpha) * log_b
        offset = float(kernel.max())
        log_z = offset + np.log(np.trapezoid(np.exp(kernel - offset), theta))
        report = np.exp(kernel - log_z)
        masses.append(float(np.trapezoid(report, theta)))
        score.append(float(-np.expm1(log_z / alpha) / (1 - alpha)))
        tv.append(float(0.5 * np.trapezoid(abs(report - b), theta)))
    np.testing.assert_allclose(masses, 1, rtol=0, atol=2e-12)
    assert np.isfinite(score).all() and np.isfinite(tv).all()
    assert np.min(tv) >= -1e-12 and np.max(tv) <= 1 + 1e-12
    if mean == 0 and std == 1 or weight == 0:
        np.testing.assert_allclose(score + tv, 0, rtol=0, atol=2e-12)
    return np.array(score), np.array(tv), max(abs(np.array(masses) - 1))


def calculate(output, config=CONFIG):
    """Write the location sweep, density snapshots and numerical checks.

    Args:
        output
            Output directory.
        config
            Contamination weight, alphas, theta grid and location sweep.

    Returns:
        dict
            Numerical checks, also written to ``validation.json``.
    """
    output.mkdir(parents=True, exist_ok=True)
    grid = config["theta_grid"]
    theta = np.linspace(grid["lower"], grid["upper"], grid["points"])
    weight, alphas = config["weight"], config["alphas"]
    name, setup = "location", config["location"]
    sweep = np.linspace(setup["start"], setup["stop"], setup["points"])
    means, stds, column = sweep, np.full_like(sweep, np.sqrt(setup["variance"])), "d"
    density_means, density_stds = setup["density_locations"], [stds[0]] * 3
    results = [evaluate(theta, weight, mean, std, alphas) for mean, std in zip(means, stds)]
    header = column + ",logarithmic," + ",".join(f"alpha_{a:g}" for a in alphas)
    for index, kind in enumerate(("value", "report")):
        data = np.column_stack([sweep, np.array([row[index] for row in results])])
        np.savetxt(output / f"{name}_{kind}.csv", data, delimiter=",", header=header, comments="")
    mass_error = max(row[2] for row in results)
    exact = weight * (2 * ndtr(means / 2) - 1)
    analytic_error = float(np.max(abs(np.array([row[1][0] for row in results]) - exact)))
    assert analytic_error < 5e-8
    lower, upper = setup["density_xlim"]
    candidates = np.flatnonzero((theta >= lower) & (theta <= upper))
    indices = candidates[np.linspace(0, len(candidates) - 1, setup["density_points"], dtype=int)]
    visible = theta[indices]
    density = np.column_stack(
        [
            visible,
            np.exp(normal_logpdf(visible)),
            *[np.exp(mixture_logpdf(visible, weight, d, s)) for d, s in zip(density_means, density_stds)],
        ]
    )
    np.savetxt(output / f"{name}_density.csv", density, delimiter=",", header="theta,rho,q_0,q_1,q_2", comments="")
    # Explicit zero-contamination controls and truncation/refinement checks.
    evaluate(theta, weight, 0, 1, alphas)
    evaluate(theta, 0, 6, 5, alphas)
    base = evaluate(theta, weight, 10.0, 1.0, alphas)
    wider = evaluate(np.linspace(-78, 90, 336001), weight, 10.0, 1.0, alphas)
    finer = evaluate(np.linspace(grid["lower"], grid["upper"], 2 * grid["points"] - 1), weight, 10.0, 1.0, alphas)
    width_error = float(np.max(abs(np.r_[base[0], base[1]] - np.r_[wider[0], wider[1]])))
    refinement_error = float(np.max(abs(np.r_[base[0], base[1]] - np.r_[finer[0], finer[1]])))
    assert width_error < 1e-10 and refinement_error < 5e-8
    checks = dict(
        max_mass_error=mass_error,
        max_analytic_tv_error=analytic_error,
        max_wider_grid_change=width_error,
        max_half_spacing_change=refinement_error,
        settings=config["location"]["points"],
        theta_grid=grid,
        weight=weight,
        alphas=alphas,
    )
    (output / "validation.json").write_text(json.dumps(checks, indent=2) + "\n")
    return checks
