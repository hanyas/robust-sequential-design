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

from robayesed.envs.rewards import kalman_robust_info_gain_increment
from robayesed.envs.rewards import robust_info_gain_increment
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


def _smc_flatten(x):
    """Split SMC dynamics into pytree children (prior, kernel) and static aux data."""
    return (x.prior, x.kernel), (
        x.likelihood,
        x.ess_threshold,
        x.resample_fn,
        x.num_particles,
        x.objective,
    )


def _smc_unflatten(aux, children):
    """Rebuild SMC dynamics from pytree aux data and children."""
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
    """Belief-conditioned transition with an alpha-tilted SMC posterior and resample-move updates.

    Attributes:
        prior: Prior
            Prior over the model parameters.
        likelihood: Likelihood
            Observation likelihood.
        kernel: Kernel
            MCMC move kernel applied after resampling.
        ess_threshold: float
            ESS fraction of the particle count below which the belief is resampled and moved.
        resample_fn: Callable
            Resampling function for the belief particles.
        num_particles: int
            Number of belief particles.
        objective: Objective
            Information objective defining the tilted target.
    """

    prior: Prior
    likelihood: Likelihood
    kernel: Kernel
    ess_threshold: float
    resample_fn: Callable = systematic_resampling
    num_particles: int = 128
    objective: Objective = "sibson"

    @property
    def obs_dim(self) -> int:
        """Observation dimension."""
        return self.likelihood.obs_dim

    @property
    def design_dim(self) -> int:
        """Design dimension."""
        return self.likelihood.design_dim

    @property
    def param_dim(self) -> int:
        """Parameter dimension."""
        return self.likelihood.param_dim

    def sample(
        self,
        rng_key: Array,
        alpha: float,
        belief: SMCBelief,
        observation: Array,
        design: Array,
    ) -> Array:
        """Sample next observations from each belief's nominal posterior predictive.

        Args:
            rng_key: Array
                Random keys, one per batch element.
            alpha: float
                Robustness parameter of the tilted beliefs.
            belief: SMCBelief
                Alpha-tilted beliefs, batched over the leading axis.
            observation: Array
                Current observations, shape (N, obs_dim).
            design: Array
                Designs, shape (N, design_dim).

        Returns:
            Array
                Next observations, shape (N, obs_dim).
        """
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
        """Draw a particle by nominal weight and sample its next observation."""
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
        """Log density of next observations under each belief's nominal posterior predictive.

        Args:
            next_observation: Array
                Next observations, shape (N, obs_dim).
            alpha: float
                Robustness parameter of the tilted beliefs.
            belief: SMCBelief
                Alpha-tilted beliefs, batched over the leading axis.
            observation: Array
                Current observations, shape (N, obs_dim).
            design: Array
                Designs, shape (N, design_dim).

        Returns:
            Array
                Log predictive densities, shape (N,).
        """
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
        """Nominal-weighted particle-mixture log density for one belief."""
        nominal_log_weights, _ = nominal_log_weights_from_alpha(belief, alpha, self.objective)
        log_liks = jax.vmap(self.likelihood.log_prob, in_axes=(None, 0, None, None))(
            next_observation, belief.particles, observation, design
        )
        return jax.nn.logsumexp(nominal_log_weights + log_liks)

    def reward(
        self,
        alpha: float,
        next_observation: Array,
        belief: SMCBelief,
        observation: Array,
        design: Array,
    ) -> Array:
        """Particle estimate of the robust one-step information gain under ``objective``.

        Args:
            alpha: float
                Robustness parameter of the tilted beliefs.
            next_observation: Array
                Next observations, shape (N, obs_dim).
            belief: SMCBelief
                Alpha-tilted beliefs before the update, batched over the leading axis.
            observation: Array
                Current observations, shape (N, obs_dim).
            design: Array
                Designs, shape (N, design_dim).

        Returns:
            Array
                Log information increments, shape (N,).
        """
        return self._reward_vmapped(alpha, next_observation, belief, observation, design)

    @partial(jax.vmap, in_axes=(None, None, 0, 0, 0, 0))
    def _reward_vmapped(
        self,
        alpha: float,
        next_observation: Array,
        belief: SMCBelief,
        observation: Array,
        design: Array,
    ) -> Array:
        """Robust log increment for one belief from its per-particle likelihoods."""
        log_liks = jax.vmap(self.likelihood.log_prob, in_axes=(None, 0, None, None))(
            next_observation, belief.particles, observation, design
        )
        log_increment, _ = robust_info_gain_increment(alpha, belief, log_liks, objective=self.objective)
        return log_increment

    def init_belief(self, rng_key: Array, alpha: float = 1.0) -> SMCBelief:
        """Sample the initial particle belief from the prior.

        Args:
            rng_key: Array
                Random key.
            alpha: float
                Robustness parameter of the initial tilted belief.

        Returns:
            SMCBelief
                Unbatched belief with ``num_particles`` particles.
        """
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
        """Condition each belief on the transition into ``observations[:, time_index]``.

        Reweights by the new likelihood, then resamples and moves when the ESS drops below threshold.

        Args:
            rng_key: Array
                Random keys, one per batch element.
            alpha: float
                Robustness parameter of the tilted beliefs.
            belief: SMCBelief
                Alpha-tilted beliefs, batched over the leading axis.
            observations: Array
                Observation histories, shape (N, T + 1, obs_dim).
            designs: Array
                Design histories, shape (N, T, design_dim).
            time_index: int
                Index of the newest observation, at least one.

        Returns:
            tuple[SMCBelief, BeliefInfo]
                Updated beliefs and per-step diagnostics.
        """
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
        """Reweight one belief and resample-move it when the ESS drops below threshold."""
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
                objective=self.objective,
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
    """Split Kalman dynamics into the pytree child (prior) and static aux data."""
    return (x.prior,), (x.likelihood, x.objective)


def _kalman_unflatten(aux, children):
    """Rebuild Kalman dynamics from pytree aux data and children."""
    likelihood, objective = aux
    return KalmanBeliefDynamics(prior=children[0], likelihood=likelihood, objective=objective)


class KalmanBeliefDynamics(NamedTuple):
    """Closed-form belief-conditioned transition for the linear-Gaussian case.

    Attributes:
        prior: Prior
            Gaussian prior with ``mean``, ``cov``, and ``to_belief()``.
        likelihood: GaussianLikelihood
            Linear-Gaussian observation likelihood.
        objective: Objective
            Information objective defining the tilted target.
    """

    prior: Prior
    likelihood: GaussianLikelihood
    objective: Objective = "sibson"

    @property
    def obs_dim(self) -> int:
        """Observation dimension."""
        return self.likelihood.obs_dim

    @property
    def design_dim(self) -> int:
        """Design dimension."""
        return self.likelihood.design_dim

    @property
    def param_dim(self) -> int:
        """Parameter dimension."""
        return self.likelihood.param_dim

    def init_belief(self, rng_key: Array, alpha: float = 1.0) -> KalmanBelief:
        """Build the initial Gaussian belief from the prior.

        Args:
            rng_key: Array
                Unused random key.
            alpha: float
                Robustness parameter of the initial tilted belief.

        Returns:
            KalmanBelief
                Unbatched Gaussian belief.
        """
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
        """Kalman-update each belief on the transition into ``observations[:, time_index]``.

        Args:
            rng_key: Array
                Random keys, one per batch element.
            alpha: float
                Robustness parameter of the tilted beliefs.
            belief: KalmanBelief
                Alpha-tilted beliefs, batched over the leading axis.
            observations: Array
                Observation histories, shape (N, T + 1, obs_dim).
            designs: Array
                Design histories, shape (N, T, design_dim).
            time_index: int
                Index of the newest observation, at least one.

        Returns:
            tuple[KalmanBelief, BeliefInfo]
                Updated beliefs and per-step diagnostics.
        """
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
        """Kalman-update one belief; ESS and move acceptance are reported as NaN."""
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
        """Sample next observations from each belief's nominal posterior predictive.

        Args:
            rng_key: Array
                Random keys, one per batch element.
            alpha: float
                Robustness parameter of the tilted beliefs.
            belief: KalmanBelief
                Alpha-tilted beliefs, batched over the leading axis.
            observation: Array
                Current observations, shape (N, obs_dim).
            design: Array
                Designs, shape (N, design_dim).

        Returns:
            Array
                Next observations, shape (N, obs_dim).
        """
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
        """Draw parameters from the nominal Gaussian posterior and sample the next observation."""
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
        """Log density of next observations under each belief's nominal posterior predictive.

        Args:
            next_observation: Array
                Next observations, shape (N, obs_dim).
            alpha: float
                Robustness parameter of the tilted beliefs.
            belief: KalmanBelief
                Alpha-tilted beliefs, batched over the leading axis.
            observation: Array
                Current observations, shape (N, obs_dim).
            design: Array
                Designs, shape (N, design_dim).

        Returns:
            Array
                Log predictive densities, shape (N,).
        """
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
        """Closed-form Gaussian predictive log density for one belief."""
        nominal = nominal_kalman_belief(belief, self.prior, alpha, self.objective)
        H, h, R = self.likelihood.statistics(observation, design)
        pred_mean = H @ nominal.mean + h
        pred_cov = R + H @ nominal.cov @ H.T
        dist = distrax.MultivariateNormalFullCovariance(loc=pred_mean, covariance_matrix=pred_cov)
        return dist.log_prob(next_observation)

    def reward(
        self,
        alpha: float,
        next_observation: Array,
        belief: KalmanBelief,
        observation: Array,
        design: Array,
    ) -> Array:
        """Closed-form robust one-step information gain under ``objective``.

        Args:
            alpha: float
                Robustness parameter of the tilted beliefs.
            next_observation: Array
                Next observations, shape (N, obs_dim).
            belief: KalmanBelief
                Alpha-tilted beliefs before the update, batched over the leading axis.
            observation: Array
                Current observations, shape (N, obs_dim).
            design: Array
                Designs, shape (N, design_dim).

        Returns:
            Array
                Information increments, shape (N,).
        """
        return self._reward_vmapped(alpha, next_observation, belief, observation, design)

    @partial(jax.vmap, in_axes=(None, None, 0, 0, 0, 0))
    def _reward_vmapped(
        self,
        alpha: float,
        next_observation: Array,
        belief: KalmanBelief,
        observation: Array,
        design: Array,
    ) -> Array:
        """Closed-form robust increment for one belief."""
        return kalman_robust_info_gain_increment(
            alpha=alpha,
            likelihood=self.likelihood,
            prior=self.prior,
            belief=belief,
            next_observation=next_observation,
            observation=observation,
            design=design,
            objective=self.objective,
        )


jax.tree_util.register_pytree_node(KalmanBeliefDynamics, _kalman_flatten, _kalman_unflatten)
