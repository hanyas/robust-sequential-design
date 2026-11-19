"""Bernoulli pointwise gains, with no observation or likelihood model."""

import json
from pathlib import Path

import numpy as np

CONFIG = json.loads(Path(__file__).with_name("config.json").read_text())


def entropy(probability, alpha=0.5):
    if not 0 < alpha < 1:
        raise ValueError("Require 0 < alpha < 1.")
    z = np.asarray(probability, dtype=float)
    if not np.isfinite(z).all() or ((z < 0) | (z > 1)).any():
        raise ValueError("Probabilities must be finite and in [0, 1].")
    return np.log(z**alpha + (1 - z) ** alpha) / (1 - alpha)


def gains(posterior, pi=0.9, alpha=0.5):
    if not 0 < pi < 1:
        raise ValueError("Require 0 < pi < 1.")
    h = entropy(posterior, alpha)
    z = np.asarray(posterior, dtype=float)
    return {
        "sibson": np.log(z**alpha * pi ** (1 - alpha) + (1 - z) ** alpha * (1 - pi) ** (1 - alpha)) / (alpha - 1),
        "arimoto": entropy(pi, alpha) - h,
    }


def calculate(pi=0.9, alpha=0.5, points=4001):
    if points < 3:
        raise ValueError("Use at least three grid points.")
    z = np.unique(np.r_[np.linspace(0, 1, points), pi, 0.5, 1 - pi])
    values = gains(z, pi, alpha)
    checks = {"pi": pi, "alpha": alpha, "grid_points": len(z), "units": "nats", "states": {}}
    for state in (pi, 0.5, 1 - pi):
        checks["states"][f"{state:.12g}"] = {k: float(v) for k, v in gains(state, pi, alpha).items()}
    assert all(np.isfinite(v).all() for v in values.values())
    assert values["sibson"].min() >= -1e-14
    np.testing.assert_allclose(list(gains(pi, pi, alpha).values()), 0, atol=1e-14)
    np.testing.assert_allclose(gains(1 - pi, pi, alpha)["arimoto"], 0, atol=1e-14)
    np.testing.assert_allclose(values["arimoto"], gains(1 - z, pi, alpha)["arimoto"], atol=1e-14)
    np.testing.assert_allclose(z[np.argmin(values["sibson"])], pi, atol=1e-12)
    np.testing.assert_allclose(z[np.argmin(values["arimoto"])], 0.5, atol=1e-12)
    if pi == 0.9 and alpha == 0.5:
        np.testing.assert_allclose(list(gains(0.5).values()), [np.log(1.25), -np.log(1.25)], atol=1e-14)
        np.testing.assert_allclose(list(gains(0.1).values()), [-2 * np.log(0.6), 0], atol=1e-14)
    return z, values, checks


def export(output, config=CONFIG):
    output.mkdir(parents=True, exist_ok=True)
    columns, checks = [], {}
    pi, alphas = config["prior"], config["alphas"]
    for alpha in alphas:
        z, values, checks[alpha] = calculate(pi, alpha, config["source_points"])
        columns.extend([values["sibson"], values["arimoto"]])
    data = np.column_stack([z, *columns])
    kept = {0, len(data) - 1}
    kept.update(int(np.argmin(abs(z - v))) for v in (1 - pi, 0.5, pi))
    while len(kept) < config["plotted_points"]:
        error, middle = -1.0, None
        indices = sorted(kept)
        for left, right in zip(indices[:-1], indices[1:]):
            if right - left < 2:
                continue
            t = (z[left : right + 1] - z[left]) / (z[right] - z[left])
            linear = data[left, 1:] + t[:, None] * (data[right, 1:] - data[left, 1:])
            errors = np.max(abs(data[left : right + 1, 1:] - linear), axis=1)
            index = int(np.argmax(errors))
            if errors[index] > error:
                error, middle = errors[index], left + index
        if middle is None or error <= 0:
            break
        kept.add(middle)
    selected = data[sorted(kept)]
    error = max(
        float(np.max(abs(np.interp(z, selected[:, 0], selected[:, j]) - data[:, j]))) for j in range(1, data.shape[1])
    )
    np.savetxt(
        output / "pointwise_gain.csv",
        selected,
        delimiter=",",
        comments="",
        header="posterior," + ",".join(f"{name}_alpha_{a:g}" for a in alphas for name in ("sibson", "arimoto")),
    )
    validation = dict(
        prior=pi,
        alphas=alphas,
        plotted_points=len(selected),
        max_interpolation_error_nats=error,
        numerical_checks=checks,
    )
    (output / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    return validation
