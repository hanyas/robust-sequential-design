from typing import NamedTuple

from jax import Array
from jax import numpy as jnp


class LinearConfig(NamedTuple):
    horizon: int = 50
    step_size: float = 0.05
    init_obs: Array = jnp.array([0.0, 0.0])
    prior_mean: Array = jnp.array([14.7, 0.0, 3.0])
    prior_scale: Array = jnp.sqrt(jnp.array([0.1, 0.01, 0.1]))
    diffusion_scale: float = 0.1
    design_scale: float = 2.5
    design_shift: float = 0.0
