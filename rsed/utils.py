from __future__ import annotations

from functools import partial
import math
from pathlib import Path
import pickle
from typing import Any, Sequence, TypeVar

import jax
from jax import Array
from jax import random
import jax.numpy as jnp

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

    Writes the pure-dict form of ``nnx.state(module)`` (host numpy
    arrays), so the file is independent of device placement and of the
    module object itself; only a structurally identical module can load
    it back.

    Args:
        path: str | Path
            Destination file path.
        module:
            NNX module whose state is saved.
    """
    from flax import nnx

    state = jax.device_get(nnx.state(module).to_pure_dict())
    with open(path, "wb") as f:
        pickle.dump(state, f)


def load_module_state(path: str | Path, module) -> None:
    """Load a state saved by :func:`save_module_state` into ``module``.

    The module is updated in place and must be structurally identical
    to the one that was saved (same architecture and shapes).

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
    state.replace_by_pure_dict(pure_state)
    nnx.update(module, state)


def select_option(title: str, options: Sequence[str], default: int = 0) -> int:
    """Single-choice terminal menu driven by the arrow keys.

    Renders the options below ``title``, moves the cursor with the
    up/down arrows, and confirms with Enter. When stdin is not a TTY
    (piped, scripted, or CI runs) no prompt is shown and ``default`` is
    returned, so non-interactive callers keep working unchanged.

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

    A non-empty ``explicit`` path bypasses the menu and is returned when it
    exists. Otherwise the ``limit`` newest files in ``directory`` matching
    ``pattern`` are offered as a timestamped menu whose final entry
    (``opt_out_label``) opts out, returning ``None``. On a non-TTY the menu
    auto-picks the newest match (see :func:`select_option`), so scripted
    runs stay silent.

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

    Compiled executables are written under ``directory`` and reused across
    runs with matching shapes, so the (often multi-minute) first compile of
    a large graph is paid once and later runs load it in seconds. Call
    before the first jitted computation.

    Args:
        directory: str | Path
            Directory for the on-disk cache.
        min_compile_time_secs: float
            Only cache compilations slower than this; ``0`` caches every
            compilation regardless of how quick it was.
    """
    jax.config.update("jax_compilation_cache_dir", str(directory))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", min_compile_time_secs)
