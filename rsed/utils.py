from __future__ import annotations

import math
from functools import partial
from typing import Any, TypeVar

import jax
import jax.numpy as jnp
from jax import Array, random

from rsed.types import SMCBelief

T = TypeVar("T")


@partial(jax.jit, static_argnames=("data_size", "batch_size", "skip_last"))
def batch_data(
    rng_key: Array,
    data_size: int,
    batch_size: int,
    skip_last: bool = True,
) -> list[Array]:
    """
    Generates batches of data indices by shuffling the data indices randomly and splitting them into
    subsets of the specified batch size. Optionally, incomplete batches can be included or excluded.

    Args:
        rng_key (Array): Random key for deterministic shuffling of the data indices.
        data_size (int): Total number of data points to batch.
        batch_size (int): Size of each batch.
        skip_last (bool, optional): Whether to exclude the last incomplete batch when the data
            size is not perfectly divisible by the batch size. Defaults to True.

    Returns:
        list[Array]: A list of arrays, where each array contains indices corresponding to a batch
            of the specified size.
    """
    batch_idx = random.permutation(rng_key, data_size)

    if skip_last:
        # Skip incomplete batch
        num_batches = data_size // batch_size
        batch_idx = batch_idx[: num_batches * batch_size]
    else:
        # Include incomplete batch
        num_batches = math.ceil(data_size / batch_size)

    return jnp.array_split(batch_idx, num_batches)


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
