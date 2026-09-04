"""Linear-in-parameter dynamics."""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from typing import Callable
from typing import NamedTuple

import distrax
import jax.numpy as jnp
from distrax import Block
from distrax import MultivariateNormalDiag
from distrax import ScalarAffine
from jax import Array
from jax.typing import ArrayLike

from robayesed.inference.types import Kernel
from robayesed.inference.weights import systematic_resampling
from robayesed.types import KalmanBelief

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


class GaussianMixturePrior(NamedTuple):
    r"""Finite Gaussian-mixture prior with full component covariances."""

    log_weights: Array
    means: Array
    covs: Array

    def _dist(self) -> distrax.MixtureSameFamily:
        return distrax.MixtureSameFamily(
            mixture_distribution=distrax.Categorical(logits=self.log_weights),
            components_distribution=distrax.MultivariateNormalFullCovariance(
                loc=self.means,
                covariance_matrix=self.covs,
            ),
        )

    def log_prob(self, theta: Array) -> Array:
        return self._dist().log_prob(theta)

    def sample(self, rng_key: Array, sample_shape: tuple[int, ...]) -> Array:
        return self._dist().sample(seed=rng_key, sample_shape=sample_shape)


class LinearLikelihood(NamedTuple):
    obs_dim: int = 2
    param_dim: int = 3
    design_dim: int = 1
    step_size: float = 0.05
    noise_scale: float = 0.1
    jitter_scale: float = 1e-4

    def _bijector(self):
        return Block(ScalarAffine(shift=_DESIGN_SHIFT, scale=_DESIGN_SCALE), ndims=1)

    def _feature(self, obs: Array, design: Array) -> Array:
        q, dq = obs
        u = self._bijector().forward(design)
        return jnp.hstack([jnp.array([-jnp.sin(q), -dq]), u])

    def _drift(self, theta: Array, obs: Array, design: Array) -> Array:
        _, dq = obs
        acceleration = self._feature(obs, design) @ theta
        return self.step_size * jnp.array([dq, acceleration])

    def _noise_std(self) -> Array:
        base = jnp.array([0.0, self.noise_scale])
        return jnp.sqrt(self.step_size) * base + self.jitter_scale

    def _dist(self, theta: Array, obs: Array, design: Array) -> MultivariateNormalDiag:
        loc = obs + self._drift(theta, obs, design)
        return MultivariateNormalDiag(loc=loc, scale_diag=self._noise_std())

    def init(self, rng_key: Array) -> Array:
        return jnp.zeros(2)

    @partial(jnp.vectorize, signature="(k),(p),(o),(d)->(o)", excluded={0})
    def sample(self, rng_key: Array, theta: Array, observations: Array, design: Array) -> Array:
        return self._dist(theta, observations, design).sample(seed=rng_key)

    @partial(jnp.vectorize, signature="(o),(p),(o),(d)->()", excluded={0})
    def log_prob(
        self,
        next_observations: Array,
        theta: Array,
        observations: Array,
        design: Array,
    ) -> Array:
        return self._dist(theta, observations, design).log_prob(next_observations)

    def statistics(self, observation: Array, design: Array) -> tuple[Array, Array, Array]:
        _, dq = observation
        feat = self._feature(observation, design)
        H = self.step_size * jnp.stack([jnp.zeros_like(feat), feat])
        h = observation + self.step_size * jnp.array([dq, jnp.zeros_like(dq)])
        R = jnp.diag(self._noise_std() ** 2)
        return H, h, R


_DEFAULT_PRIOR_MEAN = jnp.array([14.7, 0.0, 3.0])
_DEFAULT_PRIOR_STD = 0.1**0.5

_DEFAULT_GOAL = jnp.array([jnp.pi, 0.0])
_DEFAULT_GOAL_COST = jnp.array([1.0, 0.1])
_DEFAULT_DESIGN_COST = jnp.array([1e-3])
PriorStdLike = ArrayLike | Sequence[float]


def _create_prior(prior_std: PriorStdLike, prior_mean: Array | None = None) -> GaussianPrior:
    mean = _DEFAULT_PRIOR_MEAN if prior_mean is None else jnp.asarray(prior_mean)
    if mean.shape != _DEFAULT_PRIOR_MEAN.shape:
        raise ValueError(f"prior_mean must have shape {_DEFAULT_PRIOR_MEAN.shape}")

    prior_stds = jnp.asarray(prior_std)
    if prior_stds.ndim == 0:
        prior_stds = jnp.full(mean.shape, prior_stds)
    elif prior_stds.shape != mean.shape:
        raise ValueError(f"prior_std must be a scalar or have shape {mean.shape}")
    if not bool(jnp.all(jnp.isfinite(prior_stds) & (prior_stds > 0.0))):
        raise ValueError("prior_std values must be finite and positive")

    return GaussianPrior(
        mean=mean,
        cov=jnp.diag(prior_stds**2),
    )


def create_linear_ssm(
    prior_std: PriorStdLike = _DEFAULT_PRIOR_STD,
    prior_mean: Array | None = None,
):
    """Linear state-space model with the default Gaussian prior.

    Args:
        prior_std: ArrayLike
            Positive shared marginal standard deviation, or three positive
            marginal standard deviations, of the Gaussian parameter prior.
        prior_mean: Array | None
            Mean of the Gaussian parameter prior. ``None`` uses the default
            ``(14.7, 0, 3)``.

    Returns:
        SSM
            Likelihood and prior bundled for inference-only use.
    """
    from robayesed.envs.types import SSM

    return SSM(
        likelihood=LinearLikelihood(),
        prior=_create_prior(prior_std, prior_mean),
    )


def create_linear_mdp(
    theta: Array,
    goal: Array = _DEFAULT_GOAL,
    goal_cost: Array = _DEFAULT_GOAL_COST,
    design_cost: Array = _DEFAULT_DESIGN_COST,
):
    """Linear MDP with fixed parameters and a quadratic tracking reward.

    Args:
        theta: Array
            True system parameters bound into the dynamics.
        goal: Array
            Target state of the quadratic reward.
        goal_cost: Array
            Per-dimension weights on the squared state deviation.
        design_cost: Array
            Per-dimension weights on the squared design magnitude.

    Returns:
        MDP
            Dynamics and reward bundled for training.
    """
    from robayesed.envs.dynamics import ParametricDynamics
    from robayesed.envs.rewards import quadratic_reward
    from robayesed.envs.types import MDP

    likelihood = LinearLikelihood()
    dynamics = ParametricDynamics(likelihood=likelihood, theta=theta)
    reward_fn = quadratic_reward(goal=goal, goal_cost=goal_cost, design_cost=design_cost)

    return MDP(
        dynamics=dynamics,
        reward_fn=reward_fn,
    )


def create_linear_bamdp(
    kernel: Kernel,
    num_particles: int = 128,
    ess_threshold: float = 0.75,
    resample_fn: Callable[[Array, Array], Array] = systematic_resampling,
    prior_std: PriorStdLike = _DEFAULT_PRIOR_STD,
    prior_mean: Array | None = None,
):
    """Linear BA-MDP with an SMC belief and robust info-gain reward.

    Args:
        kernel: Kernel
            Rejuvenation move kernel for the inner SMC belief.
        num_particles: int
            Inner belief particles ``M``.
        ess_threshold: float
            ESS fraction triggering the inner resample-move step.
        resample_fn: Callable
            Resampling function for the belief particles.
        prior_std: ArrayLike
            Positive shared marginal standard deviation, or three positive
            marginal standard deviations, of the Gaussian parameter prior.
        prior_mean: Array | None
            Mean of the Gaussian parameter prior. ``None`` uses the default
            ``(14.7, 0, 3)``.
    Returns:
        BAMDP
            Belief dynamics and robust info-gain reward bundled
            for training.
    """
    from robayesed.envs.dynamics import SMCBeliefDynamics
    from robayesed.envs.rewards import robust_info_gain_reward
    from robayesed.envs.types import BAMDP

    likelihood = LinearLikelihood()
    prior = _create_prior(prior_std, prior_mean)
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
    )


def create_linear_kalman_bamdp(
    prior_std: PriorStdLike = _DEFAULT_PRIOR_STD,
    prior_mean: Array | None = None,
):
    """Linear BA-MDP with closed-form Kalman beliefs and rewards.

    Args:
        prior_std: ArrayLike
            Positive shared marginal standard deviation, or three positive
            marginal standard deviations, of the Gaussian parameter prior.
        prior_mean: Array | None
            Mean of the Gaussian parameter prior. ``None`` uses the default
            ``(14.7, 0, 3)``.

    Returns:
        BAMDP
            Kalman belief dynamics and closed-form robust info-gain reward
            bundled for training.
    """
    from robayesed.envs.dynamics import KalmanBeliefDynamics
    from robayesed.envs.rewards import kalman_robust_info_gain_reward
    from robayesed.envs.types import BAMDP

    likelihood = LinearLikelihood()
    prior = _create_prior(prior_std, prior_mean)
    dynamics = KalmanBeliefDynamics(prior=prior, likelihood=likelihood)
    reward_fn = kalman_robust_info_gain_reward(likelihood=likelihood, prior=prior)

    return BAMDP(
        dynamics=dynamics,
        reward_fn=reward_fn,
    )


def create_linear_mixture_bamdp(
    *,
    kernel: Kernel,
    contamination_weight: float,
    num_particles: int = 128,
    ess_threshold: float = 0.75,
    resample_fn: Callable[[Array, Array], Array] = systematic_resampling,
    prior_std: PriorStdLike = _DEFAULT_PRIOR_STD,
    prior_mean: Array | None = None,
    contamination_std: PriorStdLike = _DEFAULT_PRIOR_STD,
    contamination_mean: Array,
):
    """Linear BA-MDP using IBIS for a two-component Gaussian-mixture prior."""
    if not 0.0 < contamination_weight < 1.0:
        raise ValueError("contamination_weight must lie strictly between zero and one")

    from robayesed.envs.dynamics import SMCBeliefDynamics
    from robayesed.envs.rewards import robust_info_gain_reward
    from robayesed.envs.types import BAMDP

    likelihood = LinearLikelihood()
    nominal = _create_prior(prior_std, prior_mean)
    contaminant = _create_prior(contamination_std, contamination_mean)
    weights = jnp.asarray([1.0 - contamination_weight, contamination_weight])
    prior = GaussianMixturePrior(
        log_weights=jnp.log(weights),
        means=jnp.stack([nominal.mean, contaminant.mean]),
        covs=jnp.stack([nominal.cov, contaminant.cov]),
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
    return BAMDP(dynamics=dynamics, reward_fn=reward_fn)
