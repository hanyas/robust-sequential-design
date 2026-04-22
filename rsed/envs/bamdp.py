"""Belief-augmented MDP env: model + prior + kernel + robustness."""

from __future__ import annotations

from functools import partial
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array, random

from rsed.inference.belief import initialize_smc_belief, resample_smc_belief, smc_belief_update
from rsed.inference.utils import effective_sample_size, nominal_log_weights_from_alpha, systematic_resampling
from rsed.types import Kernel, Likelihood, Prior, PRNGKey, SMCBelief
from rsed.utils import robust_info_gain_increment


class BAMDP(NamedTuple):
    model: Likelihood
    prior: Prior
    kernel: Kernel
    alpha: float
    ess_threshold: float
    init_obs: Array
    num_time_steps: int
    resample_fn: Callable = systematic_resampling

    @property
    def obs_dim(self) -> int:
        return self.model.obs_dim

    @property
    def design_dim(self) -> int:
        return self.model.design_dim

    @property
    def param_dim(self) -> int:
        return self.model.param_dim

    @partial(jax.vmap, in_axes=(None, 0, 0, 0, 0))
    def dynamics_fn(
        self,
        rng_key: PRNGKey,
        belief: SMCBelief,
        observation: Array,
        design: Array,
    ) -> Array:
        num_particles = belief.particles.shape[0]
        theta_key, obs_key = random.split(rng_key)
        _, nominal_weights = nominal_log_weights_from_alpha(belief, self.alpha)
        idx = random.choice(theta_key, num_particles, p=nominal_weights)
        return self.model.sample(obs_key, belief.particles[idx], observation, design)

    @partial(jax.vmap, in_axes=(None, 0, 0, 0, 0))
    def reward_fn(
        self,
        next_observation: Array,
        belief: SMCBelief,
        observation: Array,
        design: Array,
    ) -> Array:
        log_liks = jax.vmap(self.model.log_prob, in_axes=(None, 0, None, None))(
            next_observation, belief.particles, observation, design
        )
        _, log_potential = robust_info_gain_increment(self.alpha, belief, log_liks)
        return log_potential

    def init_belief(self, rng_key: PRNGKey, num_particles: int) -> SMCBelief:
        return initialize_smc_belief(rng_key, self.prior, num_particles)

    @partial(jax.vmap, in_axes=(None, 0, 0, 0, 0, None))
    def belief_fn(
        self,
        rng_key: PRNGKey,
        belief: SMCBelief,
        observations: Array,
        designs: Array,
        time_index: int,
    ) -> SMCBelief:
        next_obs = observations[time_index]
        obs = observations[time_index - 1]
        design = designs[time_index - 1]

        belief = smc_belief_update(
            alpha=self.alpha,
            likelihood=self.model,
            next_observation=next_obs,
            belief=belief,
            observation=obs,
            design=design,
        )

        num_particles = belief.particles.shape[0]
        ess = effective_sample_size(belief.log_weights)
        should_move = ess < self.ess_threshold * num_particles

        resample_key, move_key = random.split(rng_key)

        def true_fn(current: SMCBelief) -> SMCBelief:
            current = resample_smc_belief(
                rng_key=resample_key,
                belief=current,
                resample_fn=self.resample_fn,
            )
            return self.kernel.apply(
                rng_key=move_key,
                alpha=self.alpha,
                prior=self.prior,
                likelihood=self.model,
                belief=current,
                observations=observations,
                designs=designs,
                time_index=time_index,
            )[0]

        def false_fn(current: SMCBelief) -> SMCBelief:
            return current

        return jax.lax.cond(should_move, true_fn, false_fn, belief)


def create_linear_bamdp(
    kernel: Kernel,
    alpha: float = 0.95,
    num_time_steps: int = 50,
    ess_threshold: float = 0.75,
) -> BAMDP:
    from rsed.envs.models.linear import GaussianPrior, LinearGaussianLikelihood
    from rsed.envs.ssm import _DEFAULT_PRIOR_MEAN, _DEFAULT_PRIOR_SCALE

    return BAMDP(
        model=LinearGaussianLikelihood(),
        prior=GaussianPrior(
            mean=_DEFAULT_PRIOR_MEAN,
            cov=jnp.diag(_DEFAULT_PRIOR_SCALE**2),
        ),
        kernel=kernel,
        alpha=alpha,
        ess_threshold=ess_threshold,
        init_obs=jnp.zeros(2),
        num_time_steps=num_time_steps,
    )
