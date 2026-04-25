"""Policy-layer utility helpers."""

from __future__ import annotations

import math
from functools import partial

import jax
import jax.numpy as jnp
from jax import Array, random

from rsed.types import PRNGKey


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
