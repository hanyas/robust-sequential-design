"""Damped pendulum generative model: linear-in-θ Gaussian transitions over (q, dq) with an affine-mapped torque control."""

from __future__ import annotations

from functools import partial
from typing import Callable, NamedTuple

import distrax
from distrax import Block
from distrax import MultivariateNormalDiag
from distrax import ScalarAffine
from jax import Array
import jax.numpy as jnp

from rsed.inference.weights import systematic_resampling
from rsed.types import KalmanBelief
from rsed.inference.types import Kernel

_DESIGN_SHIFT = 0.0
_DESIGN_SCALE = 1.0


class GaussianPrior(NamedTuple):
    r"""Gaussian prior $p(\theta) = \mathcal{N}(\mu, \Sigma)$."""

    mean: Array
    cov: Array

    def _dist(self) -> distrax.MultivariateNormalFullCovariance:
        return distrax.MultivariateNormalFullCovariance(
            loc=self.mean,
            covariance_matrix=self.cov,
        )

    def log_prob(self, theta: Array) -> Array:
        return self._dist().log_prob(theta)

    def sample(self, rng_key: Array, sample_shape: tuple[int, ...]) -> Array:
        return self._dist().sample(seed=rng_key, sample_shape=sample_shape)

    def to_belief(self) -> KalmanBelief:
        return KalmanBelief(mean=self.mean, cov=self.cov)


class PendulumLikelihood(NamedTuple):
    obs_dim: int = 2
    param_dim: int = 3
    design_dim: int = 1
    step_size: float = 0.05
    noise_scale: float = 0.1

    def _bijector(self):
        return Block(ScalarAffine(shift=_DESIGN_SHIFT, scale=_DESIGN_SCALE), ndims=1)

    def _feature(self, obs: Array, design: Array) -> Array:
        q, dq = obs
        u = self._bijector().forward(design)
        return jnp.hstack([jnp.array([-jnp.sin(q), -dq]), u])

    def _drift(self, theta: Array, obs: Array, design: Array) -> Array:
        _, dq = obs
        return self.step_size * jnp.array([dq, self._feature(obs, design) @ theta])

    def _noise_std(self) -> Array:
        base = jnp.array([0.0, self.noise_scale])
        return jnp.sqrt(self.step_size) * base + 1e-4

    def _dist(self, theta: Array, obs: Array, design: Array) -> MultivariateNormalDiag:
        loc = obs + self._drift(theta, obs, design)
        return MultivariateNormalDiag(loc=loc, scale_diag=self._noise_std())

    def init(self, rng_key: Array) -> Array:
        return jnp.zeros(2)

    @partial(jnp.vectorize, signature="(k),(p),(o),(d)->(o)", excluded={0})
    def sample(self, rng_key: Array, theta: Array, obs: Array, design: Array) -> Array:
        return self._dist(theta, obs, design).sample(seed=rng_key)

    @partial(jnp.vectorize, signature="(o),(p),(o),(d)->()", excluded={0})
    def log_prob(self, next_obs: Array, theta: Array, obs: Array, design: Array) -> Array:
        return self._dist(theta, obs, design).log_prob(next_obs)

    def statistics(self, obs: Array, design: Array) -> tuple[Array, Array, Array]:
        _, dq = obs
        feat = self._feature(obs, design)
        H = self.step_size * jnp.stack([jnp.zeros_like(feat), feat])
        h = obs + self.step_size * jnp.array([dq, 0.0])
        R = jnp.diag(self._noise_std() ** 2)
        return H, h, R


_DEFAULT_PRIOR_MEAN = jnp.array([14.7, 0.0, 3.0])
_DEFAULT_PRIOR_SCALE = jnp.sqrt(jnp.array([0.1, 0.1, 0.1]))

_DEFAULT_GOAL = jnp.array([jnp.pi, 0.0])
_DEFAULT_GOAL_COST = jnp.array([1.0, 0.1])
_DEFAULT_DESIGN_COST = jnp.array([1e-3])


def create_pendulum_ssm(num_time_steps: int = 50):
    """Pendulum state-space model with the default Gaussian prior.

    Args:
        num_time_steps: int
            Episode horizon ``T``.

    Returns:
        SSM
            Likelihood, prior, and horizon bundled for inference-only use.
    """
    from rsed.envs.types import SSM

    return SSM(
        likelihood=PendulumLikelihood(),
        prior=GaussianPrior(
            mean=_DEFAULT_PRIOR_MEAN,
            cov=jnp.diag(_DEFAULT_PRIOR_SCALE**2),
        ),
        num_time_steps=num_time_steps,
    )


def create_pendulum_mdp(
    theta: Array,
    num_time_steps: int = 100,
    goal: Array = _DEFAULT_GOAL,
    goal_cost: Array = _DEFAULT_GOAL_COST,
    design_cost: Array = _DEFAULT_DESIGN_COST,
):
    """Pendulum MDP with fixed parameters and a quadratic tracking reward.

    Args:
        theta: Array
            True system parameters bound into the dynamics.
        num_time_steps: int
            Episode horizon ``T``.
        goal: Array
            Target state of the quadratic reward.
        goal_cost: Array
            Per-dimension weights on the squared state deviation.
        design_cost: Array
            Per-dimension weights on the squared design magnitude.

    Returns:
        MDP
            Dynamics, reward, and horizon bundled for training.
    """
    from rsed.envs.dynamics import ParametricDynamics
    from rsed.envs.rewards import quadratic_reward
    from rsed.envs.types import MDP

    likelihood = PendulumLikelihood()
    dynamics = ParametricDynamics(likelihood=likelihood, theta=theta)
    reward_fn = quadratic_reward(goal=goal, goal_cost=goal_cost, design_cost=design_cost)

    return MDP(
        dynamics=dynamics,
        reward_fn=reward_fn,
        num_time_steps=num_time_steps,
    )


def create_pendulum_bamdp(
    kernel: Kernel,
    num_time_steps: int = 50,
    num_particles: int = 128,
    ess_threshold: float = 0.75,
    resample_fn: Callable = systematic_resampling,
):
    """Pendulum BA-MDP with an SMC belief and robust info-gain reward.

    Args:
        kernel: Kernel
            Rejuvenation move kernel for the inner SMC belief.
        num_time_steps: int
            Episode horizon ``T``.
        num_particles: int
            Inner belief particles ``M``.
        ess_threshold: float
            ESS fraction triggering the inner resample-move step.
        resample_fn: Callable
            Resampling function for the belief particles.

    Returns:
        BAMDP
            Belief dynamics, robust info-gain reward, and horizon bundled
            for training.
    """
    from rsed.envs.dynamics import SMCBeliefDynamics
    from rsed.envs.rewards import robust_info_gain_reward
    from rsed.envs.types import BAMDP

    likelihood = PendulumLikelihood()
    prior = GaussianPrior(
        mean=_DEFAULT_PRIOR_MEAN,
        cov=jnp.diag(_DEFAULT_PRIOR_SCALE**2),
    )
    dynamics = SMCBeliefDynamics(
        prior=prior,
        likelihood=likelihood,
        kernel=kernel,
        ess_threshold=ess_threshold,
        resample_fn=resample_fn,
        num_particles=num_particles,
    )
    reward_fn = robust_info_gain_reward(likelihood=likelihood)

    return BAMDP(
        dynamics=dynamics,
        reward_fn=reward_fn,
        num_time_steps=num_time_steps,
    )


def create_pendulum_kalman_bamdp(num_time_steps: int = 50):
    """Pendulum BA-MDP with closed-form Kalman beliefs and rewards.

    Args:
        num_time_steps: int
            Episode horizon ``T``.

    Returns:
        BAMDP
            Kalman belief dynamics, closed-form robust info-gain reward,
            and horizon bundled for training.
    """
    from rsed.envs.dynamics import KalmanBeliefDynamics
    from rsed.envs.rewards import kalman_robust_info_gain_reward
    from rsed.envs.types import BAMDP

    likelihood = PendulumLikelihood()
    prior = GaussianPrior(
        mean=_DEFAULT_PRIOR_MEAN,
        cov=jnp.diag(_DEFAULT_PRIOR_SCALE**2),
    )
    dynamics = KalmanBeliefDynamics(prior=prior, likelihood=likelihood)
    reward_fn = kalman_robust_info_gain_reward(likelihood=likelihood, prior=prior)

    return BAMDP(
        dynamics=dynamics,
        reward_fn=reward_fn,
        num_time_steps=num_time_steps,
    )
