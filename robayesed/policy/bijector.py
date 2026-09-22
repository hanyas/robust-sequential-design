from __future__ import annotations

import jax
import jax.numpy as jnp
from distrax import Bijector
from jax import Array


class Tanh(Bijector):
    """Numerically stable element-wise tanh bijector."""

    def __init__(self):
        super().__init__(event_ndims_in=0)

    def forward_log_det_jacobian(self, x: Array) -> Array:
        return 2.0 * (jnp.log(2.0) - x - jax.nn.softplus(-2.0 * x))

    def forward_and_log_det(self, x: Array) -> tuple[Array, Array]:
        return jnp.tanh(x), self.forward_log_det_jacobian(x)

    def inverse(self, y: Array) -> Array:
        # Preserve every representable interior action.
        one = jnp.ones_like(y)
        bound = jnp.nextafter(one, jnp.zeros_like(y))
        x = jnp.clip(y, -bound, bound)
        return jnp.arctanh(x)

    def inverse_and_log_det(self, y: Array) -> tuple[Array, Array]:
        x = self.inverse(y)
        return x, -self.forward_log_det_jacobian(x)
