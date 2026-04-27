"""Policy-layer utility helpers."""

from __future__ import annotations

import math
from functools import partial

import jax
import jax.numpy as jnp
from jax import Array, random

from rsed.inference.types import Particles
from rsed.types import PRNGKey, SMCBelief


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


@jax.jit
def flatten_decision_triples(
    traced_particles: Particles,
    traced_beliefs: SMCBelief,
) -> tuple[Array, Array, SMCBelief]:
    r"""Align and flatten per-step (belief, observation, design) triples.

    ``backward_tracing`` returns a ``Particles`` cloud of shape
    ``(T+1, N, ...)`` (with ``designs[0]`` a zero placeholder from the SMC
    initialisation and ``observations[T]`` the post-final observation) and a
    ``SMCBelief`` of shape ``(T, N, ...)``. The decision-time triple at step
    ``t`` is

    .. code-block::

        traced_beliefs[t]                — pre-decision belief
        traced_particles.observations[t] — observation seen at decision time
        traced_particles.designs[t + 1]  — design drawn under the above

    so the aligned arrays are obtained by dropping ``designs[0]`` and
    ``observations[T]``. This helper performs that alignment and reshapes the
    leading ``(T, N)`` axes into a single flat ``(T·N,)`` axis suitable for
    SGD over independent decision triples.

    Args:
        traced_particles: Particles
            Backward-traced particle history, leading shape ``(T+1, N, ...)``.
        traced_beliefs: SMCBelief
            Backward-traced beliefs, leading shape ``(T, N, ...)``.

    Returns:
        tuple[Array, Array, SMCBelief]
            ``(flat_designs, flat_observations, flat_beliefs)``, each with
            leading axis ``T * N``. ``flat_beliefs`` is a tree-mapped
            ``SMCBelief`` whose leaves preserve the trailing per-leaf shape.
    """
    aligned_designs = traced_particles.designs[1:]
    aligned_obs = traced_particles.observations[:-1]
    num_steps, num_particles = aligned_designs.shape[:2]
    flat_size = num_steps * num_particles

    flat_designs = aligned_designs.reshape(flat_size, -1)
    flat_obs = aligned_obs.reshape(flat_size, -1)
    flat_beliefs = jax.tree.map(
        lambda x: x.reshape(flat_size, *x.shape[2:]),
        traced_beliefs,
    )
    return flat_designs, flat_obs, flat_beliefs
