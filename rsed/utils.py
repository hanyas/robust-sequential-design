from __future__ import annotations

import math
from functools import partial
from typing import Any, TypeVar

import jax
import jax.numpy as jnp
from jax import Array, random

from rsed.types import PRNGKey, SMCBelief

T = TypeVar("T")


@partial(jax.jit, static_argnames=("data_size", "batch_size", "skip_last"))
def batch_data(
    rng_key: PRNGKey,
    data_size: int,
    batch_size: int,
    skip_last: bool = True,
) -> list[Array]:
    """Shuffle data indices and split into batches.

    Args:
        rng_key: PRNGKey
            Random key for shuffling.
        data_size: int
            Total number of data points.
        batch_size: int
            Size of each batch.
        skip_last: bool
            Whether to drop the last incomplete batch.

    Returns:
        list[Array]
            List of index arrays, one per batch.
    """
    batch_idx = random.permutation(rng_key, data_size)

    if skip_last:
        num_batches = data_size // batch_size
        batch_idx = batch_idx[: num_batches * batch_size]
    else:
        num_batches = math.ceil(data_size / batch_size)

    return jnp.array_split(batch_idx, num_batches)


def custom_split(rng_key: PRNGKey, num: int) -> tuple[Array, Array]:
    """Split a key into a new key and an array of num subkeys.

    Args:
        rng_key: PRNGKey
            Key to split.
        num: int
            Number of subkeys to generate.

    Returns:
        tuple[Array, Array]
            Updated key and array of subkeys.
    """
    keys = random.split(rng_key, num + 1)
    return keys[0], keys[1:]


def tree_take(tree: Any, indices: Array) -> Any:
    """Index into every leaf of a pytree along its leading axis.

    Args:
        tree: Any
            Pytree whose leaves are arrays (or None).
        indices: Array
            Integer indices to select.

    Returns:
        Any
            Pytree with the same structure, leaves indexed by indices.
    """
    return jax.tree.map(
        lambda x: x if x is None else x[indices],
        tree,
        is_leaf=lambda x: x is None,
    )


def prepend_tree(initial: T, history: T) -> T:
    """Prepend a single element to every leaf of a time-major pytree.

    Args:
        initial: T
            Pytree representing the element at time 0.
        history: T
            Pytree with a leading time axis of length T.

    Returns:
        T
            Pytree with a leading time axis of length T+1.
    """
    return jax.tree.map(
        lambda init, hist: jnp.concatenate([init[None, ...], hist], axis=0),
        initial,
        history,
    )


def append_tree(history: T, final: T) -> T:
    """Append a single element to every leaf of a time-major pytree.

    Args:
        history: T
            Pytree with a leading time axis of length T.
        final: T
            Pytree representing the element at time T.

    Returns:
        T
            Pytree with a leading time axis of length T+1.
    """
    return jax.tree.map(
        lambda hist, fin: jnp.concatenate([hist, fin[None, ...]], axis=0),
        history,
        final,
    )


def info_gain_increment(
    belief: SMCBelief,
    log_likelihoods: Array,
) -> Array:
    r"""Compute the one-step information gain increment.

    Args:
        belief: SMCBelief
            Current belief, before incorporating the new log-likelihoods.
        log_likelihoods: Array
            Per-particle log-likelihoods
            $\log f(x_{t+1} \mid x_t, \xi_t, \theta^{(i)})$.

    Returns:
        Array
            Scalar information gain increment $g_t$.
    """
    # Updated (unnormalized) log-weights and normalized weights
    updated_log_weights = belief.log_weights + log_likelihoods
    updated_weights = jax.nn.softmax(updated_log_weights)

    # E_{q_t}[log f_t]
    posterior_expectation = jnp.dot(updated_weights, log_likelihoods)

    # log E_{q_{t-1}}[f_t]
    log_marginal = jax.nn.logsumexp(updated_log_weights) - jax.nn.logsumexp(belief.log_weights)

    return posterior_expectation - log_marginal


def robust_info_gain_increment(
    alpha: float,
    belief: SMCBelief,
    log_likelihoods: Array,
) -> tuple[Array, Array]:
    r"""Compute the one-step robust information increment and log-potential.

    Args:
        alpha: float
            Robustness parameter in (0, 1).
        belief: SMCBelief
            Current alpha-tilted SMC belief, before incorporating
            the new log-likelihoods.
        log_likelihoods: Array
            Per-particle log-likelihoods
            $\log f(x_{t+1} \mid x_t, \xi_t, \theta^{(i)})$.

    Returns:
        tuple[Array, Array]
            Log increment $g_t^\alpha$ and log potential $\log \Psi_t$.
    """
    from rsed.inference.utils import nominal_log_weights_from_alpha

    log_nom_weights, _ = nominal_log_weights_from_alpha(belief, alpha)
    log_E_alpha_f_alpha = jax.nn.logsumexp(belief.log_weights + alpha * log_likelihoods)
    log_E_nom_f = jax.nn.logsumexp(log_nom_weights + log_likelihoods)

    log_increment = (log_E_alpha_f_alpha - alpha * log_E_nom_f) / (alpha - 1.0)
    log_potential = log_E_alpha_f_alpha / alpha - log_E_nom_f

    return log_increment, log_potential
