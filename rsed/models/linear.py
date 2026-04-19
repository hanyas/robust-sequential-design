"""
Linear pendulum model.
"""

from __future__ import annotations

from typing import Any, Callable

import jax
import jax.numpy as jnp
from distrax import Block, MultivariateNormalDiag, ScalarAffine
from jax import Array, random

from rsed.inference.belief import initialize_smc_belief, resample_smc_belief, update_smc_belief
from rsed.inference.utils import nominal_log_weights_from_alpha
from rsed.utils import info_gain_increment, robust_info_gain_increment

from rsed.types import (
    BAMDPEnv,
    ConjugateLikelihood,
    GaussianPrior,
    GenericLikelihood,
    GenericPrior,
    Kernel,
    Likelihood,
    MDPEnv,
    PRNGKey,
    Prior,
    SMCBelief,
    SSMEnv,
)

# ------------------------------------------------------------------
# Pendulum constants
# ------------------------------------------------------------------

STEP_SIZE = 0.05
NOISE_SCALE = 0.1

INIT_OBS = jnp.array([0.0, 0.0])
PRIOR_MEAN = jnp.array([14.7, 0.0, 3.0])
PRIOR_SCALE = jnp.sqrt(jnp.array([0.1, 0.01, 0.1]))

DESIGN_SCALE = 2.5
DESIGN_SHIFT = 0.0

GOAL = jnp.array([jnp.pi, 0.0])
GOAL_COST = jnp.array([1.0, 0.1])
DESIGN_COST = jnp.array([1e-3])

# ------------------------------------------------------------------
# Shared dynamics closures
# ------------------------------------------------------------------


def _make_pendulum_fns(
    step_size: float = STEP_SIZE,
    noise_scale: float = NOISE_SCALE,
    design_shift: float = DESIGN_SHIFT,
    design_scale: float = DESIGN_SCALE,
) -> tuple[Callable, Callable, Callable]:
    """Build sample, log_prob, and statistics closures for the pendulum.

    Args:
        step_size: float
            Euler discretisation step size.
        noise_scale: float
            Standard deviation of the process noise.
        design_shift: float
            Shift parameter for the design bijector.
        design_scale: float
            Scale parameter for the design bijector.

    Returns:
        tuple[Callable, Callable, Callable]
            (sample_obs, log_prob_obs, statistics) closures.
    """
    bijector = Block(ScalarAffine(shift=design_shift, scale=design_scale), ndims=1)

    def feature(observation: Array, design: Array) -> Array:
        q, dq = observation
        u = bijector.forward(design)
        x = jnp.array([-jnp.sin(q), -dq])
        return jnp.hstack([x, u])

    def drift(observation: Array, design: Array, theta: Array) -> Array:
        _, dq = observation
        feat = feature(observation, design)
        return jnp.array([dq, feat @ theta])

    def noise_std() -> Array:
        return jnp.array([0.0, noise_scale]) + 1e-8

    def sample_obs(
        rng_key: PRNGKey,
        theta: Array,
        observation: Array,
        design: Array,
    ) -> Array:
        loc = observation + step_size * drift(observation, design, theta)
        scale = jnp.sqrt(step_size) * noise_std()
        dist = MultivariateNormalDiag(loc=loc, scale_diag=scale)
        return dist.sample(seed=rng_key)

    def log_prob_obs(
        next_observation: Array,
        theta: Array,
        observation: Array,
        design: Array,
    ) -> Array:
        loc = observation + step_size * drift(observation, design, theta)
        scale = jnp.sqrt(step_size) * noise_std()
        dist = MultivariateNormalDiag(loc=loc, scale_diag=scale)
        return dist.log_prob(next_observation)

    def statistics(observation: Array, design: Array) -> tuple[Array, Array, Array]:
        _, dq = observation
        feat = feature(observation, design)
        H = step_size * jnp.stack([jnp.zeros_like(feat), feat])
        h = observation + step_size * jnp.array([dq, 0.0])
        R = step_size * jnp.diag(noise_std() ** 2)
        return H, h, R

    return sample_obs, log_prob_obs, statistics


# ------------------------------------------------------------------
# State-Space Model
# ------------------------------------------------------------------


def create_linear_ssm(horizon: int = 50) -> SSMEnv:
    """Create a generic (non-tractable) pendulum experiment.

    Args:
        horizon: int
            Number of experimental steps T.

    Returns:
        SSMEnv
            State-space model environment.
    """

    def sample_prior(rng_key: PRNGKey, sample_shape: tuple[int, ...]) -> Array:
        dist = MultivariateNormalDiag(loc=PRIOR_MEAN, scale_diag=PRIOR_SCALE)
        return dist.sample(seed=rng_key, sample_shape=sample_shape)

    def log_prob_prior(theta: Array) -> Array:
        dist = MultivariateNormalDiag(loc=PRIOR_MEAN, scale_diag=PRIOR_SCALE)
        return dist.log_prob(theta)

    sample_obs, log_prob_obs, _ = _make_pendulum_fns()

    prior = GenericPrior(sample=sample_prior, log_prob=log_prob_prior)
    likelihood = GenericLikelihood(
        obs_dim=2,
        theta_dim=3,
        design_dim=1,
        init_obs=INIT_OBS,
        sample=sample_obs,
        log_prob=log_prob_obs,
    )

    return SSMEnv(
        name="linear_ssm",
        obs_dim=2,
        theta_dim=3,
        design_dim=1,
        horizon=horizon,
        init_obs=INIT_OBS,
        prior=prior,
        likelihood=likelihood,
    )


# ------------------------------------------------------------------
# Conjugate State-Space Model
# ------------------------------------------------------------------


def create_conjugate_linear_ssm(horizon: int = 50) -> SSMEnv:
    """Create a tractable (Kalman-compatible) pendulum experiment.

    Args:
        horizon: int
            Number of experimental steps T.

    Returns:
        SSMEnv
            State-space model environment.
    """
    sample_obs, log_prob_obs, statistics = _make_pendulum_fns()

    prior = GaussianPrior(
        mean=PRIOR_MEAN,
        cov=jnp.diag(PRIOR_SCALE**2),
    )
    likelihood = ConjugateLikelihood(
        obs_dim=2,
        theta_dim=3,
        design_dim=1,
        init_obs=INIT_OBS,
        sample=sample_obs,
        log_prob=log_prob_obs,
        statistics=statistics,
    )

    return SSMEnv(
        name="linear_mdp",
        obs_dim=2,
        theta_dim=3,
        design_dim=1,
        horizon=horizon,
        init_obs=INIT_OBS,
        prior=prior,
        likelihood=likelihood,
    )


# ------------------------------------------------------------------
# MDP Environment
# ------------------------------------------------------------------


def create_linear_mdp(
    theta: Array,
    horizon: int = 100,
    goal: Array = GOAL,
    goal_cost: Array = GOAL_COST,
    design_cost: Array = DESIGN_COST,
) -> MDPEnv:
    """Create a fully-observed pendulum MDP with known parameters.

    Args:
        theta: Array
            Known parameter vector.
        horizon: int
            Episode length T.
        goal: Array
            Goal state for the cost function.
        goal_cost: Array
            Per-dimension cost weights on goal deviation.
        design_cost: Array
            Per-dimension cost weights on design effort.

    Returns:
        MDPEnv
            Fully-observed MDP environment.
    """
    sample_obs, _, _ = _make_pendulum_fns()

    def dynamics_fn(rng_key: PRNGKey, observation: Array, design: Array) -> Array:
        return sample_obs(rng_key, theta, observation, design)

    def _wrap_angle(q: Array) -> Array:
        return q % (2.0 * jnp.pi)

    def reward_fn(observation: Array, design: Array) -> Array:
        q, dq = observation
        x = jnp.array([_wrap_angle(q), dq])
        design_penalty = design_cost * jnp.square(design)
        goal_penalty = goal_cost * jnp.square(x - goal)
        return -0.5 * (jnp.sum(goal_penalty) + jnp.sum(design_penalty))

    return MDPEnv(
        name="linear_mdp",
        obs_dim=2,
        design_dim=1,
        horizon=horizon,
        init_obs=INIT_OBS,
        dynamics_fn=dynamics_fn,
        reward_fn=reward_fn,
    )


# ------------------------------------------------------------------
# BA-MDP Environment
# ------------------------------------------------------------------


def create_linear_bamdp(
    alpha: float,
    horizon: int,
    prior: Prior,
    likelihood: Likelihood,
    kernel: Kernel,
    resample_fn: Callable,
    ess_threshold: float,
) -> BAMDPEnv:
    """Create a belief-augmented MDP from a state-space model environment.

    Args:
        alpha: float
            Robustness parameter in (0, 1].
        horizon: int
            Number of experimental steps T.
        prior: Prior
            Prior distribution over theta.
        likelihood: Likelihood
            Observation model.
        kernel: Kernel
            MCMC kernel to rejuvenate particles.
        resample_fn: Callable
            Resampling function.
        ess_threshold: float
            ESS threshold for belief resampling.

    Returns:
        BAMDPEnv
            Belief-augmented MDP environment.
    """

    def dynamics_fn(rng_key: PRNGKey, belief: SMCBelief, observation: Array, design: Array) -> Array:
        num_particles = belief.particles.shape[0]
        theta_key, obs_key = random.split(rng_key)
        _, nominal_weights = nominal_log_weights_from_alpha(belief, alpha)
        idx = random.choice(theta_key, num_particles, p=nominal_weights)
        return likelihood.sample(obs_key, belief.particles[idx], observation, design)

    # def reward_fn(next_observation: Array, belief: SMCBelief, observation: Array, design: Array) -> Array:
    #     vmap_log_prob = jax.vmap(likelihood.log_prob, in_axes=(None, 0, None, None))
    #     log_liks = vmap_log_prob(next_observation, belief.particles, observation, design)
    #     return info_gain_increment(belief, log_liks)

    def reward_fn(next_observation: Array, belief: SMCBelief, observation: Array, design: Array) -> Array:
        vmap_log_prob = jax.vmap(likelihood.log_prob, in_axes=(None, 0, None, None))
        log_liks = vmap_log_prob(next_observation, belief.particles, observation, design)
        _, log_potential = robust_info_gain_increment(alpha, belief, log_liks)
        return log_potential

    def init_belief(rng_key: PRNGKey, num_particles: int) -> SMCBelief:
        return initialize_smc_belief(rng_key, prior, num_particles)

    def update_belief(
        rng_key: PRNGKey,
        belief: SMCBelief,
        observations: Array,
        designs: Array,
        time_index: int,
    ) -> SMCBelief:
        """Single IBIS step: reweight, then conditionally resample+move.

        Args:
            rng_key: PRNGKey
                Random key.
            belief: SMCBelief
                Current belief particles.
            observations: Array
                Full observation cache, (T+1, obs_dim).
            designs: Array
                Full design cache, (T, design_dim).
            time_index: int
                Current time step (1-indexed).

        Returns:
            SMCBelief
                Updated belief after reweight and conditional resample+move.
        """
        from rsed.inference.utils import effective_sample_size

        # Extract the latest transition: p(x_t | x_{t-1}, xi_t, theta)
        next_observation = observations[time_index]
        observation = observations[time_index - 1]
        design = designs[time_index - 1]

        # 1. Reweight
        belief = update_smc_belief(
            alpha=alpha,
            likelihood=likelihood,
            next_observation=next_observation,
            belief=belief,
            observation=observation,
            design=design,
        )

        # 2. Conditionally resample + move
        num_particles = belief.particles.shape[0]
        ess = effective_sample_size(belief.log_weights)
        should_move = ess < ess_threshold * num_particles

        resample_key, move_key = random.split(rng_key)

        def true_fn(current: SMCBelief) -> tuple[SMCBelief, Array]:
            current = resample_smc_belief(
                rng_key=resample_key,
                belief=current,
                resample_fn=resample_fn,
            )
            return kernel.apply(
                rng_key=move_key,
                alpha=alpha,
                prior=prior,
                likelihood=likelihood,
                belief=current,
                observations=observations,
                designs=designs,
                time_index=time_index,
            )[0]

        def false_fn(current: SMCBelief) -> tuple[SMCBelief, Array]:
            return current

        belief = jax.lax.cond(should_move, true_fn, false_fn, belief)
        return belief

    return BAMDPEnv(
        name="linear_bamdp",
        obs_dim=2,
        theta_dim=3,
        design_dim=1,
        horizon=horizon,
        init_obs=INIT_OBS,
        dynamics_fn=dynamics_fn,
        reward_fn=reward_fn,
        init_belief=init_belief,
        update_belief=update_belief,
    )
