"""Linear-Gaussian generative model with affine design transform."""

from __future__ import annotations

from functools import partial
from typing import Callable, NamedTuple

import distrax
import jax.numpy as jnp
from distrax import Block, MultivariateNormalDiag, ScalarAffine
from jax import Array

from rsed.inference.utils import systematic_resampling
from rsed.types import KalmanBelief, Kernel, PRNGKey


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

    def sample(self, rng_key: PRNGKey, sample_shape: tuple[int, ...]) -> Array:
        return self._dist().sample(seed=rng_key, sample_shape=sample_shape)

    def to_belief(self) -> KalmanBelief:
        return KalmanBelief(mean=self.mean, cov=self.cov)


class LinearGaussianLikelihood(NamedTuple):
    obs_dim: int = 2
    design_dim: int = 1
    param_dim: int = 3
    step_size: float = 0.05
    noise_scale: float = 0.1
    design_shift: float = 0.0
    design_scale: float = 1.0

    def _bijector(self):
        return Block(ScalarAffine(shift=self.design_shift, scale=self.design_scale), ndims=1)

    def _feature(self, obs: Array, design: Array) -> Array:
        q, dq = obs
        u = self._bijector().forward(design)
        return jnp.hstack([jnp.array([-jnp.sin(q), -dq]), u])

    def _drift(self, theta: Array, obs: Array, design: Array) -> Array:
        _, dq = obs
        return jnp.array([dq, self._feature(obs, design) @ theta])

    def _noise_std(self) -> Array:
        return jnp.array([0.0, self.noise_scale])

    def _dist(self, theta: Array, obs: Array, design: Array) -> MultivariateNormalDiag:
        loc = obs + self.step_size * self._drift(theta, obs, design)
        scale = jnp.sqrt(self.step_size) * self._noise_std() + 1e-4
        return MultivariateNormalDiag(loc=loc, scale_diag=scale)

    @partial(jnp.vectorize, signature="(k),(p),(o),(d)->(o)", excluded={0})
    def sample(self, rng_key: PRNGKey, theta: Array, obs: Array, design: Array) -> Array:
        return self._dist(theta, obs, design).sample(seed=rng_key)

    @partial(jnp.vectorize, signature="(o),(p),(o),(d)->()", excluded={0})
    def log_prob(self, next_obs: Array, theta: Array, obs: Array, design: Array) -> Array:
        return self._dist(theta, obs, design).log_prob(next_obs)

    def statistics(self, obs: Array, design: Array) -> tuple[Array, Array, Array]:
        _, dq = obs
        feat = self._feature(obs, design)
        H = self.step_size * jnp.stack([jnp.zeros_like(feat), feat])
        h = obs + self.step_size * jnp.array([dq, 0.0])
        scale = jnp.sqrt(self.step_size) * self._noise_std() + 1e-4
        R = jnp.diag(scale**2)
        return H, h, R


_DEFAULT_PRIOR_MEAN = jnp.array([14.7, 0.0, 3.0])
_DEFAULT_PRIOR_SCALE = jnp.sqrt(jnp.array([0.1, 0.1, 0.1]))

_DEFAULT_GOAL = jnp.array([jnp.pi, 0.0])
_DEFAULT_GOAL_COST = jnp.array([1.0, 0.1])
_DEFAULT_DESIGN_COST = jnp.array([1e-3])


def create_linear_ssm(num_time_steps: int = 50):
    from rsed.envs.types import SSM

    return SSM(
        likelihood=LinearGaussianLikelihood(design_scale=1.0),
        prior=GaussianPrior(
            mean=_DEFAULT_PRIOR_MEAN,
            cov=jnp.diag(_DEFAULT_PRIOR_SCALE**2),
        ),
        init_obs=jnp.zeros(2),
        num_time_steps=num_time_steps,
    )


def create_linear_mdp(
    theta: Array,
    num_time_steps: int = 100,
    goal: Array = _DEFAULT_GOAL,
    goal_cost: Array = _DEFAULT_GOAL_COST,
    design_cost: Array = _DEFAULT_DESIGN_COST,
):
    from rsed.envs.dynamics import ParametricDynamics
    from rsed.envs.rewards import quadratic_reward
    from rsed.envs.types import MDP

    likelihood = LinearGaussianLikelihood(design_scale=2.5)
    dynamics = ParametricDynamics(likelihood=likelihood, theta=theta)
    reward_fn = quadratic_reward(goal=goal, goal_cost=goal_cost, design_cost=design_cost)

    return MDP(
        dynamics=dynamics,
        reward_fn=reward_fn,
        init_obs=jnp.zeros(2),
        num_time_steps=num_time_steps,
    )


def create_linear_bamdp(
    kernel: Kernel,
    num_time_steps: int = 50,
    num_particles: int = 128,
    ess_threshold: float = 0.75,
    resample_fn: Callable = systematic_resampling,
):
    from rsed.envs.dynamics import SMCBeliefDynamics
    from rsed.envs.rewards import robust_info_gain_reward
    from rsed.envs.types import BAMDP

    likelihood = LinearGaussianLikelihood()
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
        init_obs=jnp.zeros(2),
        num_time_steps=num_time_steps,
    )


def create_linear_kalman_bamdp(num_time_steps: int = 50):
    from rsed.envs.dynamics import KalmanBeliefDynamics
    from rsed.envs.rewards import kalman_robust_info_gain_reward
    from rsed.envs.types import BAMDP

    likelihood = LinearGaussianLikelihood(design_scale=1.0)
    prior = GaussianPrior(
        mean=_DEFAULT_PRIOR_MEAN,
        cov=jnp.diag(_DEFAULT_PRIOR_SCALE**2),
    )
    dynamics = KalmanBeliefDynamics(prior=prior, likelihood=likelihood)
    reward_fn = kalman_robust_info_gain_reward(likelihood=likelihood, prior=prior)

    return BAMDP(
        dynamics=dynamics,
        reward_fn=reward_fn,
        init_obs=jnp.zeros(2),
        num_time_steps=num_time_steps,
    )
