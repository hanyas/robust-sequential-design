"""Pointwise Sibson and Arimoto gains of a Bernoulli posterior against its prior."""

import json
from pathlib import Path

import numpy as np

CONFIG = json.loads(Path(__file__).with_name("config.json").read_text())


def entropy(probability, alpha):
    """Rényi entropy of a Bernoulli distribution.

    Args:
        probability
            Success probabilities in [0, 1].
        alpha
            Order in (0, 1).

    Returns:
        np.ndarray
            Entropy in nats.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0, 1)")
    z = np.asarray(probability, dtype=float)
    if not np.isfinite(z).all() or ((z < 0) | (z > 1)).any():
        raise ValueError("probabilities must be finite and in [0, 1]")
    return np.log(z**alpha + (1 - z) ** alpha) / (1 - alpha)


def gains(posterior, prior, alpha):
    """Pointwise gains of a Bernoulli posterior relative to its prior.

    Args:
        posterior
            Posterior success probabilities in [0, 1].
        prior
            Prior success probability in (0, 1).
        alpha
            Order in (0, 1).

    Returns:
        dict[str, np.ndarray]
            ``sibson``, the Rényi divergence of the posterior from the prior, and ``arimoto``, the
            Rényi entropy reduction.
    """
    if not 0 < prior < 1:
        raise ValueError("prior must lie in (0, 1)")
    h = entropy(posterior, alpha)
    z = np.asarray(posterior, dtype=float)
    return {
        "sibson": np.log(z**alpha * prior ** (1 - alpha) + (1 - z) ** alpha * (1 - prior) ** (1 - alpha)) / (alpha - 1),
        "arimoto": entropy(prior, alpha) - h,
    }


def evaluate(prior, alpha, points):
    """Gains on a posterior grid that contains the prior, 1/2 and one minus the prior, with identity checks.

    Args:
        prior
            Prior success probability in (0, 1).
        alpha
            Order in (0, 1).
        points
            Number of uniform grid points in [0, 1].

    Returns:
        tuple[np.ndarray, dict, dict]
            Posterior grid, gains on the grid, and the gains at the three landmark posteriors.
    """
    if points < 3:
        raise ValueError("use at least three grid points")
    z = np.unique(np.r_[np.linspace(0, 1, points), prior, 0.5, 1 - prior])
    values = gains(z, prior, alpha)
    assert all(np.isfinite(v).all() for v in values.values())
    assert values["sibson"].min() >= -1e-14
    np.testing.assert_allclose(list(gains(prior, prior, alpha).values()), 0, atol=1e-14)
    np.testing.assert_allclose(gains(1 - prior, prior, alpha)["arimoto"], 0, atol=1e-14)
    np.testing.assert_allclose(values["arimoto"], gains(1 - z, prior, alpha)["arimoto"], atol=1e-14)
    np.testing.assert_allclose(z[np.argmin(values["sibson"])], prior, atol=1e-12)
    np.testing.assert_allclose(z[np.argmin(values["arimoto"])], 0.5, atol=1e-12)
    landmarks = {
        f"{state:.12g}": {name: float(value) for name, value in gains(state, prior, alpha).items()}
        for state in (prior, 0.5, 1 - prior)
    }
    return z, values, landmarks


def select_points(data, required, count):
    """Greedily choose the rows whose piecewise-linear interpolant has the smallest maximum error.

    Args:
        data
            Table whose first column is the abscissa.
        required
            Row indices that are always kept.
        count
            Number of rows to keep.

    Returns:
        list[int]
            Sorted indices of the kept rows.
    """
    z, kept = data[:, 0], set(required)
    while len(kept) < count:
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
    return sorted(kept)


def calculate(output, config=CONFIG):
    """Write the plotted gain table and its numerical checks.

    Args:
        output
            Output directory.
        config
            Prior, alphas, source grid size and plotted point budget.

    Returns:
        dict
            Numerical checks, also written to ``validation.json``.
    """
    output.mkdir(parents=True, exist_ok=True)
    prior, alphas = config["prior"], config["alphas"]
    columns, landmarks = [], {}
    for alpha in alphas:
        z, values, landmarks[alpha] = evaluate(prior, alpha, config["source_points"])
        columns.extend([values["sibson"], values["arimoto"]])
    data = np.column_stack([z, *columns])
    required = {0, len(data) - 1, *(int(np.argmin(abs(z - v))) for v in (1 - prior, 0.5, prior))}
    selected = data[select_points(data, required, config["plotted_points"])]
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
    checks = dict(
        prior=prior,
        alphas=alphas,
        grid_points=len(z),
        plotted_points=len(selected),
        max_interpolation_error_nats=error,
        landmark_gains_nats=landmarks,
    )
    (output / "validation.json").write_text(json.dumps(checks, indent=2) + "\n")
    return checks
