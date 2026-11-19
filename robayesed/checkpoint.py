"""Save and restore NNX module state."""

from __future__ import annotations

import pickle
from pathlib import Path

import jax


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
