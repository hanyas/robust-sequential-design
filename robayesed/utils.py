from __future__ import annotations

import math
from functools import partial
from pathlib import Path
from typing import TypeVar

import jax
import jax.numpy as jnp
from jax import Array
from jax import random

# Preserve the original utility import paths.
from robayesed.checkpoint import load_module_state as load_module_state
from robayesed.checkpoint import save_module_state as save_module_state
from robayesed.client import format_metrics as format_metrics
from robayesed.client import select_checkpoint as select_checkpoint
from robayesed.client import select_option as select_option

T = TypeVar("T")


def custom_split(rng_key: Array, num: int) -> tuple[Array, Array]:
    """Split a key into a new key and an array of num subkeys.

    Args:
        rng_key: Array
            Key to split.
        num: int
            Number of subkeys to generate.

    Returns:
        tuple[Array, Array]
            Updated key and array of subkeys.
    """
    keys = random.split(rng_key, num + 1)
    return keys[0], keys[1:]


def tree_take(tree: T, indices: Array) -> T:
    """Index into every leaf of a pytree along its leading axis.

    Args:
        tree: T
            Pytree whose leaves are arrays (or None).
        indices: Array
            Integer indices to select.

    Returns:
        T
            Pytree with the same structure, leaves indexed by indices.
    """
    return jax.tree.map(
        lambda x: x if x is None else x[indices],
        tree,
        is_leaf=lambda x: x is None,
    )


def tree_buffer(initial: T, num_slots: int) -> T:
    """Allocate batch-major time buffers seeded with the slot-0 entry.

    Args:
        initial: T
            Pytree of batch-leading entries, written at slot ``0``.
        num_slots: int
            Number of time slots to allocate.

    Returns:
        T
            Pytree with leaves of shape ``(batch, num_slots, ...)``,
            zero everywhere except slot ``0``.
    """
    return jax.tree.map(
        lambda leaf: jnp.zeros((leaf.shape[0], num_slots, *leaf.shape[1:]), leaf.dtype).at[:, 0].set(leaf),
        initial,
    )


def tree_write(buffers: T, time_index: Array | int, values: T) -> T:
    """Write batch-leading entries into batch-major time buffers at one slot.

    Args:
        buffers: T
            Pytree with leaves of shape ``(batch, num_slots, ...)``.
        time_index: Array | int
            Slot receiving the entries.
        values: T
            Pytree of ``(batch, ...)`` entries to write.

    Returns:
        T
            Buffers with slot ``time_index`` replaced.
    """
    return jax.tree.map(lambda buf, val: buf.at[:, time_index].set(val), buffers, values)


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


def enable_compilation_cache(directory: str | Path = ".jax_cache", *, min_compile_time_secs: float = 0.0) -> None:
    """Enable JAX's persistent on-disk compilation cache.

    Args:
        directory: str | Path
            Directory for the on-disk cache.
        min_compile_time_secs: float
            Only cache compilations slower than this; ``0`` caches every
            compilation regardless of how quick it was.
    """
    jax.config.update("jax_compilation_cache_dir", str(directory))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", min_compile_time_secs)
