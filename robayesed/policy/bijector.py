"""Numerically stable tanh bijector that squashes designs into ``(-1, 1)``."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from distrax import Bijector
from jax import Array


class Tanh(Bijector):
    """Numerically stable element-wise tanh bijector."""

    def __init__(self):
        """Declare an element-wise bijector with scalar events."""
        super().__init__(event_ndims_in=0)

    def forward_log_det_jacobian(self, x: Array) -> Array:
        """Log-derivative of tanh, computed via softplus for stability.

        Args:
            x: Array
                Unconstrained input.

        Returns:
            Array
                Element-wise log-det Jacobian at ``x``.
        """
        return 2.0 * (jnp.log(2.0) - x - jax.nn.softplus(-2.0 * x))

    def forward_and_log_det(self, x: Array) -> tuple[Array, Array]:
        """Apply tanh and return its log-det Jacobian.

        Args:
            x: Array
                Unconstrained input.

        Returns:
            tuple[Array, Array]
                ``(tanh(x), log_det)``.
        """
        return jnp.tanh(x), self.forward_log_det_jacobian(x)

    def inverse(self, y: Array) -> Array:
        """Inverse tanh, clipping ``y`` to the largest representable interior value.

        Args:
            y: Array
                Squashed value in ``[-1, 1]``.

        Returns:
            Array
                Finite ``arctanh`` of the clipped input.
        """
        # Preserve every representable interior design.
        one = jnp.ones_like(y)
        bound = jnp.nextafter(one, jnp.zeros_like(y))
        x = jnp.clip(y, -bound, bound)
        return jnp.arctanh(x)

    def inverse_and_log_det(self, y: Array) -> tuple[Array, Array]:
        """Invert tanh and return the inverse log-det Jacobian.

        Args:
            y: Array
                Squashed value in ``[-1, 1]``.

        Returns:
            tuple[Array, Array]
                ``(x, -forward_log_det_jacobian(x))`` with ``x = inverse(y)``.
        """
        x = self.inverse(y)
        return x, -self.forward_log_det_jacobian(x)
