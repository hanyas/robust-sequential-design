"""Concrete sample-able transition objects wrapping likelihoods."""

from __future__ import annotations

from functools import partial
from typing import Callable
from typing import NamedTuple

import distrax
import jax
import jax.numpy as jnp
from jax import Array
from jax import random

from robayesed.inference.ibis import initialize_smc_belief
from robayesed.inference.ibis import resample_smc_belief
from robayesed.inference.ibis import update_smc_belief
from robayesed.inference.kalman import initialize_kalman_belief
from robayesed.inference.kalman import nominal_kalman_belief
from robayesed.inference.kalman import update_kalman_belief
from robayesed.inference.tilting import nominal_log_weights_from_alpha
from robayesed.inference.types import Kernel
from robayesed.inference.weights import effective_sample_size
from robayesed.inference.weights import systematic_resampling
from robayesed.objectives import Objective
from robayesed.types import BeliefInfo
from robayesed.types import GaussianLikelihood
from robayesed.types import KalmanBelief
from robayesed.types import Likelihood
from robayesed.types import Prior
from robayesed.types import SMCBelief

_NAN = jnp.array(jnp.nan)


class ParametricDynamics(NamedTuple):
    r"""Transition obtained by fixing $\theta$ in a :class:`Likelihood`."""

    likelihood: Likelihood
    theta: Array

    @property
    def obs_dim(self) -> int:
        return self.likelihood.obs_dim

    @property
    def design_dim(self) -> int:
        return self.likelihood.design_dim

    def sample(self, rng_key: Array, observation: Array, design: Array) -> Array:
        return self.likelihood.sample(rng_key, self.theta, observation, design)

    def log_prob(self, next_observation: Array, observation: Array, design: Array) -> Array:
        return self.likelihood.log_prob(next_observation, self.theta, observation, design)


def _smc_flatten(x):
    return (x.prior, x.kernel), (
        x.likelihood,
        x.ess_threshold,
        x.resample_fn,
        x.num_particles,
        x.objective,
    )


def _smc_unflatten(aux, children):
    likelihood, ess_threshold, resample_fn, num_particles, objective = aux
    prior, kernel = children
    return SMCBeliefDynamics(
        prior=prior,
        likelihood=likelihood,
        kernel=kernel,
        ess_threshold=ess_threshold,
        resample_fn=resample_fn,
        num_particles=num_particles,
        objective=objective,
    )


class SMCBeliefDynamics(NamedTuple):
    r"""Belief-conditioned transition with $\alpha$-tilted posterior sampling."""

    prior: Prior
    likelihood: Likelihood
    kernel: Kernel
    ess_threshold: float
    resample_fn: Callable = systematic_resampling
    num_particles: int = 128
    objective: Objective = "sibson"

    @property
    def obs_dim(self) -> int:
        return self.likelihood.obs_dim

    @property
    def design_dim(self) -> int:
        return self.likelihood.design_dim

    @property
    def param_dim(self) -> int:
        return self.likelihood.param_dim

    def sample(
        self,
        rng_key: Array,
        alpha: float,
        belief: SMCBelief,
        observation: Array,
        design: Array,
    ) -> Array:
        return self._sample_vmapped(rng_key, alpha, belief, observation, design)

    @partial(jax.vmap, in_axes=(None, 0, None, 0, 0, 0))
    def _sample_vmapped(
        self,
        rng_key: Array,
        alpha: float,
        belief: SMCBelief,
        observation: Array,
        design: Array,
    ) -> Array:
        num_particles = belief.particles.shape[0]
        theta_key, obs_key = random.split(rng_key)
        _, nominal_weights = nominal_log_weights_from_alpha(belief, alpha, self.objective)
        idx = random.choice(theta_key, num_particles, p=nominal_weights)
        return self.likelihood.sample(obs_key, belief.particles[idx], observation, design)

    def log_prob(
        self,
        next_observation: Array,
        alpha: float,
        belief: SMCBelief,
        observation: Array,
        design: Array,
    ) -> Array:
        return self._log_prob_vmapped(next_observation, alpha, belief, observation, design)

    @partial(jax.vmap, in_axes=(None, 0, None, 0, 0, 0))
    def _log_prob_vmapped(
        self,
        next_observation: Array,
        alpha: float,
        belief: SMCBelief,
        observation: Array,
        design: Array,
    ) -> Array:
        nominal_log_weights, _ = nominal_log_weights_from_alpha(belief, alpha, self.objective)
        log_liks = jax.vmap(self.likelihood.log_prob, in_axes=(None, 0, None, None))(
            next_observation, belief.particles, observation, design
        )
        return jax.nn.logsumexp(nominal_log_weights + log_liks)

    def init_belief(self, rng_key: Array, alpha: float = 1.0) -> SMCBelief:
        return initialize_smc_belief(rng_key, self.prior, self.num_particles, alpha=alpha, objective=self.objective)

    def update_belief(
        self,
        rng_key: Array,
        alpha: float,
        belief: SMCBelief,
        observations: Array,
        designs: Array,
        time_index: int,
    ) -> tuple[SMCBelief, BeliefInfo]:
        return self._update_belief_vmapped(rng_key, alpha, belief, observations, designs, time_index)

    @partial(jax.vmap, in_axes=(None, 0, None, 0, 0, 0, None))
    def _update_belief_vmapped(
        self,
        rng_key: Array,
        alpha: float,
        belief: SMCBelief,
        observations: Array,
        designs: Array,
        time_index: int,
    ) -> tuple[SMCBelief, BeliefInfo]:
        next_obs = observations[time_index]
        obs = observations[time_index - 1]
        design = designs[time_index - 1]

        belief = update_smc_belief(
            alpha=alpha,
            likelihood=self.likelihood,
            next_observation=next_obs,
            belief=belief,
            observation=obs,
            design=design,
        )

        num_particles = belief.particles.shape[0]
        ess = effective_sample_size(belief.log_weights)
        should_move = ess < self.ess_threshold * num_particles

        resample_key, move_key = random.split(rng_key)

        def do_move(current: SMCBelief) -> tuple[SMCBelief, Array]:
            current = resample_smc_belief(
                rng_key=resample_key,
                belief=current,
                resample_fn=self.resample_fn,
                ess_threshold=self.ess_threshold,
            )
            # Preserve the call contract of existing custom Sibson kernels.
            objective_kwargs: dict[str, Objective] = {"objective": self.objective} if self.objective != "sibson" else {}
            return self.kernel.apply(
                rng_key=move_key,
                alpha=alpha,
                prior=self.prior,
                likelihood=self.likelihood,
                belief=current,
                observations=observations,
                designs=designs,
                time_index=time_index,
                **objective_kwargs,
            )

        def no_move(current: SMCBelief) -> tuple[SMCBelief, Array]:
            return current, _NAN

        next_belief, move_acceptance = jax.lax.cond(should_move, do_move, no_move, belief)
        info = BeliefInfo(
            ess=ess,
            resampled=should_move,
            move_acceptance=move_acceptance,
        )
        return next_belief, info


jax.tree_util.register_pytree_node(SMCBeliefDynamics, _smc_flatten, _smc_unflatten)


def _kalman_flatten(x):
    return (x.prior,), (x.likelihood, x.objective)


def _kalman_unflatten(aux, children):
    likelihood, objective = aux
    return KalmanBeliefDynamics(prior=children[0], likelihood=likelihood, objective=objective)


class KalmanBeliefDynamics(NamedTuple):
    r"""Closed-form belief-conditioned transition for the linear-Gaussian case."""

    prior: Prior
    likelihood: GaussianLikelihood
    objective: Objective = "sibson"

    @property
    def obs_dim(self) -> int:
        return self.likelihood.obs_dim

    @property
    def design_dim(self) -> int:
        return self.likelihood.design_dim

    @property
    def param_dim(self) -> int:
        return self.likelihood.param_dim

    def init_belief(self, rng_key: Array, alpha: float = 1.0) -> KalmanBelief:
        return initialize_kalman_belief(self.prior, alpha=alpha, objective=self.objective)

    def update_belief(
        self,
        rng_key: Array,
        alpha: float,
        belief: KalmanBelief,
        observations: Array,
        designs: Array,
        time_index: int,
    ) -> tuple[KalmanBelief, BeliefInfo]:
        return self._update_belief_vmapped(rng_key, alpha, belief, observations, designs, time_index)

    @partial(jax.vmap, in_axes=(None, 0, None, 0, 0, 0, None))
    def _update_belief_vmapped(
        self,
        rng_key: Array,
        alpha: float,
        belief: KalmanBelief,
        observations: Array,
        designs: Array,
        time_index: int,
    ) -> tuple[KalmanBelief, BeliefInfo]:
        next_obs = observations[time_index]
        obs = observations[time_index - 1]
        design = designs[time_index - 1]
        next_belief = update_kalman_belief(
            alpha=alpha,
            belief=belief,
            likelihood=self.likelihood,
            next_observation=next_obs,
            observation=obs,
            design=design,
        )
        info = BeliefInfo(
            ess=_NAN,
            resampled=jnp.zeros((), dtype=bool),
            move_acceptance=_NAN,
        )
        return next_belief, info

    def sample(
        self,
        rng_key: Array,
        alpha: float,
        belief: KalmanBelief,
        observation: Array,
        design: Array,
    ) -> Array:
        return self._sample_vmapped(rng_key, alpha, belief, observation, design)

    @partial(jax.vmap, in_axes=(None, 0, None, 0, 0, 0))
    def _sample_vmapped(
        self,
        rng_key: Array,
        alpha: float,
        belief: KalmanBelief,
        observation: Array,
        design: Array,
    ) -> Array:
        theta_key, obs_key = random.split(rng_key)
        nominal = nominal_kalman_belief(belief, self.prior, alpha, self.objective)
        theta = random.multivariate_normal(theta_key, nominal.mean, nominal.cov)
        return self.likelihood.sample(obs_key, theta, observation, design)

    def log_prob(
        self,
        next_observation: Array,
        alpha: float,
        belief: KalmanBelief,
        observation: Array,
        design: Array,
    ) -> Array:
        return self._log_prob_vmapped(next_observation, alpha, belief, observation, design)

    @partial(jax.vmap, in_axes=(None, 0, None, 0, 0, 0))
    def _log_prob_vmapped(
        self,
        next_observation: Array,
        alpha: float,
        belief: KalmanBelief,
        observation: Array,
        design: Array,
    ) -> Array:
        nominal = nominal_kalman_belief(belief, self.prior, alpha, self.objective)
        H, h, R = self.likelihood.statistics(observation, design)
        pred_mean = H @ nominal.mean + h
        pred_cov = R + H @ nominal.cov @ H.T
        dist = distrax.MultivariateNormalFullCovariance(loc=pred_mean, covariance_matrix=pred_cov)
        return dist.log_prob(next_observation)


jax.tree_util.register_pytree_node(KalmanBeliefDynamics, _kalman_flatten, _kalman_unflatten)
