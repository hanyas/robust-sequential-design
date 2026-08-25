"""The shared ensemble Q-head consumed by all three critic variants."""

from __future__ import annotations

import jax.numpy as jnp
from flax import nnx
from jax import Array

from robayesed.arch import MLP


class CriticHead(nnx.Module):
    """Scalar Q-head wrapping an MLP from (hidden, design) to a scalar."""

    def __init__(self, decoder: MLP):
        """Store the MLP that implements the head.

        Args:
            decoder: MLP
                Maps the concatenation of hidden state and design to a
                single scalar Q-value.
        """
        self.decoder = decoder

    def evaluate(self, hidden: Array, design: Array) -> Array:
        """Evaluate Q at a single (hidden, design) pair.

        Args:
            hidden: Array
                Hidden state, shape (..., hidden_dim).
            design: Array
                Design, shape (..., design_dim).

        Returns:
            Array
                Scalar Q-value, shape (...,).
        """
        x = jnp.concatenate([hidden, design], axis=-1)
        return jnp.squeeze(self.decoder(x), axis=-1)
