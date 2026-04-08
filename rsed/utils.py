from __future__ import annotations

from typing import Any, TypeVar

import jax
import jax.numpy as jnp
from jax import Array

from rsed.types import SMCBelief

T = TypeVar("T")


def custom_split(rng_key: Array, num: int) -> tuple[Array, Array]:
    from jax import random

    keys = random.split(rng_key, num + 1)
    return keys[0], keys[1:]


def tree_take(tree: Any, indices: Array) -> Any:
    return jax.tree.map(
        lambda x: x if x is None else x[indices],
        tree,
        is_leaf=lambda x: x is None,
    )


def prepend_tree(initial: T, history: T) -> T:
    return jax.tree.map(
        lambda init, hist: jnp.concatenate([init[None, ...], hist], axis=0),
        initial,
        history,
    )


def append_tree(history: T, final: T) -> T:
    return jax.tree.map(
        lambda hist, fin: jnp.concatenate([hist, fin[None, ...]], axis=0),
        history,
        final,
    )


def stagewise_log_potential(
    belief: SMCBelief,
    alpha: float,
    log_likelihoods: Array,
) -> tuple[Array, Array]:
    """One-step robust information increment and log-potential.

    Both are computed from the current alpha-tilted belief (b_t^alpha) and
    per-particle log f(x_{t+1} | x_t, xi_t, theta^(i)), using a single shared
    particle cloud (Section 4 of the paper):

        g_t^alpha = 1/(alpha-1) * [log E_{b^alpha}[f^alpha] - alpha * log E_b[f]]
        log Psi_t = (1/alpha) * log E_{b^alpha}[f^alpha] - log E_b[f]
                  = eta_alpha * g_t^alpha,   eta_alpha = (alpha-1)/alpha.

    The nominal expectation E_b[f] is recovered by deterministic reweighting
    of the alpha-tilted particles (no second particle system needed).

    Args:
        belief:          current alpha-tilted SMC belief, *before* incorporating
                         the new log-likelihoods.
        alpha:           tempering parameter in (0, 1).
        log_likelihoods: (N,) per-particle log f(x_{t+1} | x_t, xi_t, theta^(i)).

    Returns:
        log_increment: g_t^alpha (additive decomposition of the terminal gain).
        log_potential: log Psi_t (Feynman-Kac multiplicative potential).
    """
    from rsed.inference.utils import nominal_log_weights_from_alpha

    log_E_alpha_f_alpha = jax.nn.logsumexp(belief.log_weights + alpha * log_likelihoods)
    log_nom_weights, _ = nominal_log_weights_from_alpha(belief, alpha)
    log_E_nom_f = jax.nn.logsumexp(log_nom_weights + log_likelihoods)

    log_increment = (log_E_alpha_f_alpha - alpha * log_E_nom_f) / (alpha - 1.0)
    log_potential = log_E_alpha_f_alpha / alpha - log_E_nom_f

    return log_increment, log_potential
