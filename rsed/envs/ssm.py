"""State-space model env: model + prior over parameters."""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array

from rsed.types import Likelihood, Prior


class SSM(NamedTuple):
    model: Likelihood
    prior: Prior
    init_obs: Array
    num_time_steps: int

    @property
    def obs_dim(self) -> int:
        return self.model.obs_dim

    @property
    def design_dim(self) -> int:
        return self.model.design_dim

    @property
    def param_dim(self) -> int:
        return self.model.param_dim


_DEFAULT_PRIOR_MEAN = jnp.array([14.7, 0.0, 3.0])
_DEFAULT_PRIOR_SCALE = jnp.sqrt(jnp.array([0.1, 0.01, 0.1]))


def create_linear_ssm(num_time_steps: int = 50) -> SSM:
    from rsed.envs.models.linear import GaussianPrior, LinearGaussianLikelihood

    return SSM(
        model=LinearGaussianLikelihood(),
        prior=GaussianPrior(
            mean=_DEFAULT_PRIOR_MEAN,
            cov=jnp.diag(_DEFAULT_PRIOR_SCALE**2),
        ),
        init_obs=jnp.zeros(2),
        num_time_steps=num_time_steps,
    )
