from __future__ import annotations

import math
import pickle
from functools import partial
from pathlib import Path
from typing import Any
from typing import Sequence
from typing import TypeVar

import jax
import jax.numpy as jnp
from jax import Array
from jax import random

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


def save_module_state(path: str | Path, module) -> None:
    """Serialise a module's variable state to a pickle file.

    Args:
        path: str | Path
            Destination file path.
        module:
            NNX module whose state is saved.
    """
    from flax import nnx

    state = jax.device_get(nnx.to_pure_dict(nnx.state(module)))
    with open(path, "wb") as f:
        pickle.dump(state, f)


def load_module_state(path: str | Path, module) -> None:
    """Load a state saved by :func:`save_module_state` into ``module``.

    Args:
        path: str | Path
            Source file path.
        module:
            NNX module receiving the state.
    """
    from flax import nnx

    with open(path, "rb") as f:
        pure_state = pickle.load(f)
    state = nnx.state(module)
    nnx.replace_by_pure_dict(state, pure_state)
    nnx.update(module, state)


def select_option(title: str, options: Sequence[str], default: int = 0) -> int:
    """Single-choice terminal menu driven by the arrow keys.

    Args:
        title: str
            Prompt printed above the options.
        options: Sequence[str]
            Choices to display, one per line.
        default: int
            Index returned without prompting when stdin is not a TTY;
            also the initially highlighted option.

    Returns:
        int
            Index of the chosen option.
    """
    import sys
    import termios
    import tty

    if not sys.stdin.isatty():
        return default

    selected = default

    def render(rewind: bool) -> None:
        if rewind:
            sys.stdout.write(f"\x1b[{len(options)}A")
        for index, option in enumerate(options):
            cursor = "> " if index == selected else "  "
            sys.stdout.write(f"\x1b[2K{cursor}{option}\n")
        sys.stdout.flush()

    print(title)
    render(rewind=False)

    descriptor = sys.stdin.fileno()
    saved_attributes = termios.tcgetattr(descriptor)
    try:
        tty.setcbreak(descriptor)
        while True:
            char = sys.stdin.read(1)
            if char == "\x1b" and sys.stdin.read(1) == "[":
                arrow = sys.stdin.read(1)
                if arrow == "A":
                    selected = (selected - 1) % len(options)
                elif arrow == "B":
                    selected = (selected + 1) % len(options)
            elif char in ("\r", "\n"):
                return selected
            elif char == "\x03":
                raise KeyboardInterrupt
            render(rewind=True)
    finally:
        termios.tcsetattr(descriptor, termios.TCSADRAIN, saved_attributes)


def select_checkpoint(
    explicit: str | Path,
    directory: str | Path,
    pattern: str,
    *,
    title: str,
    opt_out_label: str,
    limit: int = 5,
) -> Path | None:
    """Resolve a checkpoint to load, optionally via an interactive menu.

    Args:
        explicit: str | Path
            Explicit checkpoint path; empty falls back to the menu.
        directory: str | Path
            Directory scanned for candidate checkpoints.
        pattern: str
            Glob pattern for candidate files within ``directory``.
        title: str
            Prompt shown above the menu.
        opt_out_label: str
            Label of the final, opt-out menu entry.
        limit: int
            Maximum number of newest candidates to offer.

    Returns:
        Path | None
            The chosen checkpoint path, or ``None`` if none was selected.
    """
    from datetime import datetime

    if explicit:
        path = Path(explicit)
        return path if path.exists() else None

    directory = Path(directory)
    if not directory.is_dir():
        return None
    candidates = sorted(directory.glob(pattern), key=lambda f: f.stat().st_mtime, reverse=True)[:limit]
    if not candidates:
        return None

    options = [f"{f.name}  ({datetime.fromtimestamp(f.stat().st_mtime):%Y-%m-%d %H:%M:%S})" for f in candidates]
    options.append(opt_out_label)
    choice = select_option(title, options)
    return candidates[choice] if choice < len(candidates) else None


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


def format_metrics(metrics: dict[str, Any]) -> str:
    """Render a metrics dict as a Stable-Baselines3-style table block.

    Args:
        metrics: dict[str, Any]
            Ordered ``{key: value}`` pairs. Insertion order is preserved,
            so keys sharing a ``"section/"`` prefix should be listed
            together to appear under one header.

    Returns:
        str
            The multi-line table, ready to ``print``.
    """

    def _format(value: Any) -> str:
        return f"{value:.3g}" if isinstance(value, float) else str(value)

    rows: dict[tuple[str | None, str], str] = {}
    tag = None
    for key, value in metrics.items():
        if "/" in key:
            tag = key[: key.index("/") + 1]
            rows[(tag, tag)] = ""
            name = "   " + key[len(tag) :]
        else:
            name = key
        rows[(tag, name)] = _format(value)

    key_width = max(len(name) for _, name in rows)
    val_width = max((len(value) for value in rows.values()), default=0)
    rule = "-" * (key_width + val_width + 7)

    lines = [rule]
    for (_, name), value in rows.items():
        lines.append(f"| {name}{' ' * (key_width - len(name))} | {value}{' ' * (val_width - len(value))} |")
    lines.append(rule)
    return "\n".join(lines)
