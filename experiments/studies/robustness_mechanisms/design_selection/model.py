"""Exact objectives for the accepted categorical diagnostic-design example."""

import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp, xlogy

CONFIG = json.loads(Path(__file__).with_name("config.json").read_text())
RARE_STATES = CONFIG["rare_states"]
RARE_MASS = CONFIG["rare_mass"]
SUCCESS = np.array([CONFIG["common_success"], CONFIG["rare_success"]])
SPECTRUM_ALPHAS = np.array(CONFIG["spectrum_alphas"])
PROGRESSION_ALPHAS = np.round(
    np.linspace(CONFIG["progression"]["start"], CONFIG["progression"]["stop"], CONFIG["progression"]["points"]), 2
)


def information(prior, channel, alpha):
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
    # Outcomes with identically zero probability at boundary designs are omitted
    # only when evaluating Bayes posteriors; full matrices remain in the artifacts.
    results = [information(prior, c[:, c.sum(axis=0) > 0], alpha) for c in channels]
    return np.array([r[0] for r in results]).T, max(r[1]["error"] for r in results)


def build(success=SUCCESS, rare_mass=RARE_MASS, rare_states=RARE_STATES, noise=0):
    success = np.asarray(success)
    if success.shape != (2, 10) or not np.all((success > 0) & (success < 1)):
        raise ValueError("Expected two groups and ten strictly interior success rates.")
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

    Returns (..., criterion, design), ordered Log, Sibson, Arimoto.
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
