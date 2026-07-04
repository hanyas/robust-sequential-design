"""Concrete sample-able transition objects wrapping likelihoods."""

from __future__ import annotations

from functools import partial
from typing import Callable, NamedTuple

import distrax
import jax
from jax import Array
from jax import random
import jax.numpy as jnp

from rsed.inference.ibis import initialize_smc_belief
from rsed.inference.ibis import resample_smc_belief
from rsed.inference.ibis import update_smc_belief
from rsed.inference.kalman import initialize_kalman_belief
from rsed.inference.kalman import nominal_kalman_belief
from rsed.inference.kalman import update_kalman_belief
from rsed.inference.tilting import nominal_log_weights_from_alpha
from rsed.inference.weights import effective_sample_size
from rsed.inference.weights import systematic_resampling
from rsed.types import BeliefInfo
from rsed.types import GaussianLikelihood
from rsed.types import KalmanBelief
from rsed.inference.types import Kernel
from rsed.types import Likelihood
from rsed.types import Prior
from rsed.types import SMCBelief


class ParametricDynamics(NamedTuple):
    r"""Transition obtained by fixing $\theta$ in a :class:`Likelihood`.

    Implements the :class:`rsed.types.Dynamics` protocol: ``sample`` and
    ``log_prob`` over $(x_t, \xi_t) \mapsto x_{t+1}$, with the parameter
    bound at construction time.
    """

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
    )


def _smc_unflatten(aux, children):
    likelihood, ess_threshold, resample_fn, num_particles = aux
    prior, kernel = children
    return SMCBeliefDynamics(
        prior=prior,
        likelihood=likelihood,
        kernel=kernel,
        ess_threshold=ess_threshold,
        resample_fn=resample_fn,
        num_particles=num_particles,
    )


class SMCBeliefDynamics(NamedTuple):
    r"""Belief-conditioned transition with $\alpha$-tilted posterior sampling.

    Implements :class:`rsed.types.BeliefDynamics`. Holds the likelihood,
    the prior used to initialise the SMC belief, the refresh kernel, and
    the resampling configuration. The robustness parameter $\alpha$ is
    **not** stored on the object: it is supplied by the caller at every
    method invocation so the same dynamics can be reused across
    robustness levels.

    The kernel travels in the pytree *children* (see ``_smc_flatten``),
    not in the static aux data, so kernels carrying trainable parameter
    state (:class:`rsed.inference.proposal.LearnedIndependenceKernel`)
    enter jitted sweeps as traced data rather than being baked into the
    compiled trace as stale constants. Every kernel class must therefore
    be registered as a pytree.
    """

    prior: Prior
    likelihood: Likelihood
    kernel: Kernel
    ess_threshold: float
    resample_fn: Callable = systematic_resampling
    num_particles: int = 128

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
        _, nominal_weights = nominal_log_weights_from_alpha(belief, alpha)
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
        nominal_log_weights, _ = nominal_log_weights_from_alpha(belief, alpha)
        log_liks = jax.vmap(self.likelihood.log_prob, in_axes=(None, 0, None, None))(
            next_observation, belief.particles, observation, design
        )
        return jax.nn.logsumexp(nominal_log_weights + log_liks)

    def init_belief(self, rng_key: Array) -> SMCBelief:
        return initialize_smc_belief(rng_key, self.prior, self.num_particles)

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
            return self.kernel.apply(
                rng_key=move_key,
                alpha=alpha,
                prior=self.prior,
                likelihood=self.likelihood,
                belief=current,
                observations=observations,
                designs=designs,
                time_index=time_index,
            )

        def no_move(current: SMCBelief) -> tuple[SMCBelief, Array]:
            return current, jnp.nan

        next_belief, move_acceptance = jax.lax.cond(should_move, do_move, no_move, belief)
        info = BeliefInfo(
            ess=ess,
            resampled=should_move,
            move_acceptance=move_acceptance,
        )
        return next_belief, info


jax.tree_util.register_pytree_node(SMCBeliefDynamics, _smc_flatten, _smc_unflatten)


def _kalman_flatten(x):
    return (x.prior,), (x.likelihood,)


def _kalman_unflatten(aux, children):
    (likelihood,) = aux
    return KalmanBeliefDynamics(prior=children[0], likelihood=likelihood)


class KalmanBeliefDynamics(NamedTuple):
    r"""Closed-form belief-conditioned transition for the linear-Gaussian case."""

    prior: Prior
    likelihood: GaussianLikelihood

    @property
    def obs_dim(self) -> int:
        return self.likelihood.obs_dim

    @property
    def design_dim(self) -> int:
        return self.likelihood.design_dim

    @property
    def param_dim(self) -> int:
        return self.likelihood.param_dim

    def init_belief(self, rng_key: Array) -> KalmanBelief:
        return initialize_kalman_belief(self.prior)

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
            ess=jnp.nan,
            resampled=jnp.zeros((), dtype=bool),
            move_acceptance=jnp.nan,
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
        nominal = nominal_kalman_belief(belief, self.prior, alpha)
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
        nominal = nominal_kalman_belief(belief, self.prior, alpha)
        H, h, R = self.likelihood.statistics(observation, design)
        pred_mean = H @ nominal.mean + h
        pred_cov = R + H @ nominal.cov @ H.T
        return distrax.MultivariateNormalFullCovariance(loc=pred_mean, covariance_matrix=pred_cov).log_prob(
            next_observation
        )


jax.tree_util.register_pytree_node(KalmanBeliefDynamics, _kalman_flatten, _kalman_unflatten)
