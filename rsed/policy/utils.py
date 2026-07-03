"""Policy-layer utility helpers."""

from __future__ import annotations

from functools import partial
import math

import jax
from jax import Array
from jax import random
import jax.numpy as jnp

from rsed.types import Particles
from rsed.types import SMCBelief


@partial(jax.jit, static_argnames=("data_size", "batch_size", "skip_last"))
def batch_data(
    rng_key: Array,
    data_size: int,
    batch_size: int,
    skip_last: bool = True,
) -> list[Array]:
    """Shuffle data indices and split into batches.

    Args:
        rng_key: Array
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
        if num_batches == 0:
            raise ValueError(
                f"batch_size ({batch_size}) exceeds data_size ({data_size}); "
                "no complete batch to draw with skip_last=True."
            )
        batch_idx = batch_idx[: num_batches * batch_size]
    else:
        num_batches = math.ceil(data_size / batch_size)

    return jnp.array_split(batch_idx, num_batches)


@jax.jit
def flatten_belief_triples(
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


@jax.jit
def flatten_pooled_triples(
    traced_particles: Particles,
) -> tuple[Array, Array, Array, Array]:
    r"""Build aligned ``(T * N)`` decision-triple arrays for set-policy training.

    For each ``(n, t)`` decision triple (with ``t`` 1-indexed in ``1..T``), the
    aligned row contains the trajectory's full observation/design cache, the
    1-indexed step, and the chosen design at that step. Trajectory data is
    materialised once per step (``T`` repeats per trajectory) so that every
    array shares a leading ``T * N`` axis indexable by a single batch slice.

    Triple ordering is row-major over ``(t, n)``: row ``t * N + n`` corresponds
    to step ``t + 1`` in trajectory ``n``.

    Args:
        traced_particles: Particles
            Backward-traced particle history, leading shape ``(T + 1, N, ...)``.

    Returns:
        tuple[Array, Array, Array, Array]
            ``(observations, designs, time_indices, targets)``:
                - ``observations``: ``(T * N, T + 1, obs_dim)`` cache per row.
                - ``designs``: ``(T * N, T, design_dim)`` cache per row.
                - ``time_indices``: ``(T * N,)`` 1-indexed step per row.
                - ``targets``: ``(T * N, design_dim)`` chosen design per row.
    """
    obs_per_traj = jnp.swapaxes(traced_particles.observations, 0, 1)
    designs_per_traj = jnp.swapaxes(traced_particles.designs[1:], 0, 1)
    num_particles, num_steps = designs_per_traj.shape[:2]
    flat_size = num_steps * num_particles

    observations = jnp.tile(obs_per_traj, (num_steps, 1, 1))
    designs = jnp.tile(designs_per_traj, (num_steps, 1, 1))
    time_indices = jnp.repeat(jnp.arange(1, num_steps + 1, dtype=jnp.int32), num_particles)
    targets = jnp.swapaxes(designs_per_traj, 0, 1).reshape(flat_size, -1)

    return observations, designs, time_indices, targets
