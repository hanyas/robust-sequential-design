"""Gaussian-mixture score and report sensitivity on the accepted theta grid."""

import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr

CONFIG = json.loads(Path(__file__).with_name("config.json").read_text())


def normal_logpdf(theta, mean=0.0, std=1.0):
    return -0.5 * ((theta - mean) / std) ** 2 - np.log(std) - 0.5 * np.log(2 * np.pi)


def mixture_logpdf(theta, weight, mean, std):
    baseline = normal_logpdf(theta)
    if weight == 0:
        return baseline
    return np.logaddexp(np.log1p(-weight) + baseline, np.log(weight) + normal_logpdf(theta, mean, std))


def evaluate(theta, weight, mean, std, alphas):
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
    output.mkdir(parents=True, exist_ok=True)
    grid = config["theta_grid"]
    theta = np.linspace(grid["lower"], grid["upper"], grid["points"])
    weight, alphas = config["weight"], config["alphas"]
    mass_errors, analytic_errors = [], []
    for name in ("location", "variance"):
        setup = config[name]
        if name == "location":
            sweep = np.linspace(setup["start"], setup["stop"], setup["points"])
            means, stds, column = sweep, np.full_like(sweep, np.sqrt(setup["variance"])), "d"
            density_means, density_stds = setup["density_locations"], [stds[0]] * 3
        else:
            stds = np.linspace(setup["std_start"], setup["std_stop"], setup["points"])
            sweep, means, column = stds**2, np.full_like(stds, setup["location"]), "variance"
            density_means, density_stds = [setup["location"]] * 3, setup["density_stds"]
        results = [evaluate(theta, weight, mean, std, alphas) for mean, std in zip(means, stds)]
        header = column + ",logarithmic," + ",".join(f"alpha_{a:g}" for a in alphas)
        for index, kind in enumerate(("value", "report")):
            data = np.column_stack([sweep, np.array([row[index] for row in results])])
            np.savetxt(output / f"{name}_{kind}.csv", data, delimiter=",", header=header, comments="")
        mass_errors.extend(row[2] for row in results)
        if name == "location":
            exact = weight * (2 * ndtr(means / 2) - 1)
            error = float(np.max(abs(np.array([row[1][0] for row in results]) - exact)))
            assert error < 5e-8
            analytic_errors.append(error)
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
    width_errors, refinement_errors = [], []
    for mean, std in ((10.0, 1.0), (6.0, 5.0)):
        base = evaluate(theta, weight, mean, std, alphas)
        wider = evaluate(np.linspace(-78, 90, 336001), weight, mean, std, alphas)
        finer = evaluate(np.linspace(grid["lower"], grid["upper"], 2 * grid["points"] - 1), weight, mean, std, alphas)
        width_errors.append(float(np.max(abs(np.r_[base[0], base[1]] - np.r_[wider[0], wider[1]]))))
        refinement_errors.append(float(np.max(abs(np.r_[base[0], base[1]] - np.r_[finer[0], finer[1]]))))
    assert max(width_errors) < 1e-10 and max(refinement_errors) < 5e-8
    checks = dict(
        max_mass_error=max(mass_errors),
        max_analytic_tv_error=max(analytic_errors),
        max_wider_grid_change=max(width_errors),
        max_half_spacing_change=max(refinement_errors),
        settings=142,
        theta_grid=grid,
        weight=weight,
        alphas=alphas,
    )
    (output / "validation.json").write_text(json.dumps(checks, indent=2) + "\n")
    return checks
