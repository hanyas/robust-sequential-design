"""Exact objectives for the categorical design-selection example in the paper."""

import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp, xlogy

CONFIG = json.loads(Path(__file__).with_name("config.json").read_text())
RARE_STATES = CONFIG["rare_states"]
RARE_MASS = CONFIG["rare_mass"]
SUCCESS = np.array([CONFIG["common_success"], CONFIG["rare_success"]])
SPECTRUM_ALPHAS = np.array(CONFIG["spectrum_alphas"])
# The paper's five designs, as 1-based indices into the ten-design menu.
PAPER_DESIGNS = CONFIG["paper_designs"]


def information(prior, channel, alpha):
    """Log, Sibson and Arimoto values of one design, checked against a posterior-gain form.

    Args:
        prior
            Prior over states.
        channel
            Outcome probabilities per state, shape (states, outcomes).
        alpha
            Robustness parameter in (0, 1].

    Returns:
        tuple[np.ndarray, dict]
            The three values, and the predictive, per-outcome gains and cross-check error.
    """
    p, c = np.asarray(prior), np.asarray(channel)
    np.testing.assert_allclose(p.sum(), 1, atol=1e-14)
    np.testing.assert_allclose(c.sum(axis=1), 1, atol=1e-14)
    assert (p > 0).all() and (c >= 0).all() and 0 < alpha <= 1
    joint = p[:, None] * c
    predictive = joint.sum(axis=0)
    assert (predictive > 0).all()
    posterior = joint / predictive
    np.testing.assert_allclose(posterior @ predictive, p, atol=1e-14)
    log_value = float(np.sum(xlogy(joint, c / predictive)))
    if alpha == 1:
        ds = np.sum(xlogy(posterior, posterior / p[:, None]), axis=0)
        da = -np.sum(xlogy(p, p)) + np.sum(xlogy(posterior, posterior), axis=0)
        np.testing.assert_allclose([predictive @ ds, predictive @ da], log_value, atol=1e-13)
        return np.repeat(log_value, 3), dict(predictive=predictive, ds=ds, da=da, error=0.0)
    with np.errstate(divide="ignore"):
        lc, lp = np.log(c), np.log(p)
    eta = (alpha - 1) / alpha
    sibson = logsumexp(logsumexp(lp[:, None] + alpha * lc, axis=0) / alpha) / eta
    arimoto = (logsumexp(logsumexp(alpha * (lp[:, None] + lc), axis=0) / alpha) - logsumexp(alpha * lp) / alpha) / eta
    # Independent posterior-gain representation, with exact support zeros allowed.
    ds = np.log(np.sum(posterior**alpha * p[:, None] ** (1 - alpha), axis=0)) / (alpha - 1)
    da = (np.log(np.sum(p**alpha)) - np.log(np.sum(posterior**alpha, axis=0))) / (1 - alpha)
    check_s = logsumexp(np.log(predictive) + eta * ds) / eta
    check_a = logsumexp(np.log(predictive) + eta * da) / eta
    error = max(abs(sibson - check_s), abs(arimoto - check_a))
    assert error < 1e-10, error
    values = np.array([log_value, sibson, arimoto])
    assert (values >= -1e-12).all()
    return values, dict(predictive=predictive, ds=ds, da=da, error=float(error))


def exact(prior, channels, alpha):
    """Exact Log, Sibson and Arimoto values of every design.

    Args:
        prior
            Prior over states.
        channels
            Outcome probabilities per design, shape (designs, states, outcomes).
        alpha
            Robustness parameter in (0, 1].

    Returns:
        tuple[np.ndarray, float]
            Values of shape (3, designs), and the largest cross-check error.
    """
    # Outcomes with identically zero probability at boundary designs are omitted
    # only when evaluating Bayes posteriors; full matrices remain in the artifacts.
    results = [information(prior, c[:, c.sum(axis=0) > 0], alpha) for c in channels]
    return np.array([r[0] for r in results]).T, max(r[1]["error"] for r in results)


def build(success=SUCCESS, rare_mass=RARE_MASS, rare_states=RARE_STATES, noise=0):
    """Prior and per-design channels of the two-group example.

    Args:
        success
            Common and rare success rates per design, shape (2, designs).
        rare_mass
            Total prior mass of the rare states.
        rare_states
            Number of rare states.
        noise
            Weight of uniform outcome noise.

    Returns:
        tuple[np.ndarray, np.ndarray]
            Prior over the two common and the rare states, and channels of shape
            (designs, states, states + 1).
    """
    success = np.asarray(success)
    if success.ndim != 2 or success.shape[0] != 2 or not np.all((success > 0) & (success < 1)):
        raise ValueError("Expected two groups of strictly interior success rates, one column per design.")
    if not 0 < rare_mass < 1 or rare_states < 2 or not 0 <= noise < 1:
        raise ValueError("Invalid prior or noise parameters.")
    prior = np.r_[np.full(2, (1 - rare_mass) / 2), np.full(rare_states, rare_mass / rare_states)]
    channels = []
    for common, rare in success.T:
        rate = np.r_[np.full(2, common), np.full(rare_states, rare)]
        channel = np.c_[np.diag(rate), 1 - rate]
        channels.append((1 - noise) * channel + noise / channel.shape[1])
    return prior, np.array(channels)


def group_values(success=SUCCESS, rare_mass=RARE_MASS, rare_states=RARE_STATES, alpha=0.5):
    """Independent two-group reduction, vectorized over parameter batches.

    Args:
        success
            Common and rare success rates per design, shape (2, designs).
        rare_mass
            Total prior mass of the rare states.
        rare_states
            Number of rare states.
        alpha
            Robustness parameter; a batch is either all one or all in (0, 1).

    Returns:
        np.ndarray
            Values of shape (..., criterion, design), ordered Log, Sibson, Arimoto.
    """
    rates = np.asarray(success)
    w, k, a = np.asarray(rare_mass), np.asarray(rare_states), np.asarray(alpha)
    w, k, a = np.broadcast_arrays(w, k, a)
    mass = np.stack([1 - w, w], axis=-1)
    sizes = np.stack([np.full_like(k, 2), k], axis=-1)
    failure = mass[..., :, None] * (1 - rates)
    h = -np.sum(xlogy(mass, mass / sizes), axis=-1)
    log = h[..., None] + np.sum(
        xlogy(failure, failure / (sizes[..., :, None] * failure.sum(axis=-2)[..., None, :])), axis=-2
    )
    if np.all(a == 1):
        return np.stack([log, log, log], axis=-2)
    if np.any(a == 1) or np.any((a <= 0) | (a > 1)):
        raise ValueError("Evaluate alpha=1 separately from alpha<1 batches.")
    aa = a[..., None, None]

    def robust(group):
        identified = np.sum(rates * group[..., :, None] ** (1 / aa) * sizes[..., :, None] ** (1 - 1 / aa), axis=-2)
        unresolved = np.sum(group[..., :, None] * (1 - rates) ** aa, axis=-2) ** (1 / a[..., None])
        return np.log(identified + unresolved) * a[..., None] / (a[..., None] - 1)

    escort = sizes ** (1 - a[..., None]) * mass ** a[..., None]
    escort /= escort.sum(axis=-1, keepdims=True)
    return np.stack([log, robust(mass), robust(escort)], axis=-2)


def evaluate(success=SUCCESS, rare_mass=RARE_MASS, rare_states=RARE_STATES, alphas=SPECTRUM_ALPHAS, noise=0):
    """Exact values over an alpha grid, cross-checked against the two-group reduction without noise.

    Args:
        success
            Common and rare success rates per design, shape (2, designs).
        rare_mass
            Total prior mass of the rare states.
        rare_states
            Number of rare states.
        alphas
            Robustness parameters in (0, 1].
        noise
            Weight of uniform outcome noise.

    Returns:
        tuple[np.ndarray, float]
            Values of shape (alphas, 3, designs), and the largest cross-check error.
    """
    prior, channels = build(success, rare_mass, rare_states, noise)
    values, errors = [], []
    for alpha in alphas:
        value, error = exact(prior, channels, float(alpha))
        if noise == 0:
            analytic = group_values(success, rare_mass, rare_states, float(alpha))
            np.testing.assert_allclose(value, analytic, rtol=0, atol=1e-12)
            error = max(error, float(np.max(abs(value - analytic))))
        values.append(value)
        errors.append(error)
    return np.array(values), max(errors)


def paper_success():
    """Success rates of the paper's five designs.

    Returns:
        np.ndarray
            Common and rare success rates, shape (2, 5).
    """
    return SUCCESS[:, np.asarray(PAPER_DESIGNS) - 1]


def selections(success, alphas):
    """Selected (1-based) design per alpha, ordered Log, Sibson, Arimoto.

    Args:
        success
            Common and rare success rates per design, shape (2, designs).
        alphas
            Robustness parameters in (0, 1].

    Returns:
        np.ndarray
            Selected designs, shape (alphas, 3).
    """
    values, _ = evaluate(success, alphas=alphas)
    return values.argmax(axis=-1) + 1


def switch_points(success, criterion, alphas):
    """Exact alphas where the selected design changes along a grid, with the new design.

    Each switch is located by root finding between consecutive grid points.

    Args:
        success
            Common and rare success rates per design, shape (2, designs).
        criterion
            Criterion index: 0 Log, 1 Sibson, 2 Arimoto.
        alphas
            Increasing alpha grid in (0, 1].

    Returns:
        tuple[int, list[tuple[float, int]]]
            Initial design and the (alpha, new design) of each switch, both 1-based.
    """
    path = selections(success, alphas)[:, criterion]
    switches = []
    for index in np.flatnonzero(path[1:] != path[:-1]) + 1:
        old, new = path[index - 1] - 1, path[index] - 1

        def difference(alpha):
            values = group_values(success, alpha=alpha)[criterion]
            return values[new] - values[old]

        crossing = brentq(difference, alphas[index - 1], alphas[index], xtol=1e-14)
        switches.append((float(crossing), int(path[index])))
    return int(path[0]), switches


def paper_table(success=None, step=0.01):
    """Rows of the paper's design-selection table on alpha = 0, 0.1, ..., 1.

    Raw columns give the selected design at each interior tenth; display columns place each switch at
    its exact crossing rounded to the nearest tenth, as drawn in the paper.

    Args:
        success
            Success rates per design, defaulting to the paper's five designs.
        step
            Grid spacing for locating the switches.

    Returns:
        list[tuple]
            Alpha, Log design, raw Sibson and Arimoto designs (None at the endpoints), and their display
            designs.
    """
    success = paper_success() if success is None else np.asarray(success)
    tenths = np.round(np.arange(11) / 10, 1)
    coarse = selections(success, tenths[1:-1])
    shannon = int(selections(success, [1.0])[0, 0])
    if not np.all(coarse[:, 0] == shannon):
        raise ValueError("the log objective does not depend on alpha")
    fine = np.round(np.arange(tenths[1], tenths[-2] + step / 2, step), 10)
    display = {}
    for criterion in (1, 2):
        current, switches = switch_points(success, criterion, fine)
        column = []
        for alpha in tenths:
            design = current
            for crossing, new in switches:
                if alpha >= round(crossing, 1) - 1e-12:
                    design = new
            column.append(design)
        display[criterion] = column
    if display[1][-1] != shannon or display[2][-1] != shannon:
        raise ValueError("robust selections must reach the Shannon design by alpha = 1")
    rows = []
    for index, alpha in enumerate(tenths):
        interior = 0 < index < len(tenths) - 1
        robust = coarse[index - 1, 1:] if interior else (None, None)
        rows.append((float(alpha), shannon, *robust, display[1][index], display[2][index]))
    return rows
