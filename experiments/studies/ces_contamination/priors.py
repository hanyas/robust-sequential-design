"""Population contamination in CES response sensitivity, fixed per trajectory."""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from robayesed.envs.models.elasticity import ElasticityPrior


class ContaminatedSensitivityPrior(NamedTuple):
    nominal: ElasticityPrior
    probability: float
    contaminant_u_log_loc: float
    contaminant_u_log_scale: float

    def sample(self, rng_key, sample_shape):
        base_key, component_key, sensitivity_key = jax.random.split(rng_key, 3)
        theta = self.nominal.sample(base_key, sample_shape)
        contaminant_u = jnp.exp(self.contaminant_u_log_loc + self.contaminant_u_log_scale *
                               jax.random.normal(sensitivity_key, sample_shape))
        selected = jax.random.uniform(component_key, sample_shape) < self.probability
        return theta.at[..., -1].set(jnp.where(selected, contaminant_u, theta[..., -1]))

    def log_prob(self, theta):
        contaminant = self.nominal._replace(u_log_loc=self.contaminant_u_log_loc,
                                            u_log_scale=self.contaminant_u_log_scale)
        return jnp.logaddexp(jnp.log1p(-self.probability) + self.nominal.log_prob(theta),
                            jnp.log(self.probability) + contaminant.log_prob(theta))
