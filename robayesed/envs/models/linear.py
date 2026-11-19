"""Linear-in-parameter dynamics."""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from typing import Callable
from typing import NamedTuple

import jax.numpy as jnp
from distrax import Block
from distrax import MultivariateNormalDiag
from distrax import ScalarAffine
from jax import Array
from jax.typing import ArrayLike

from robayesed.envs.priors import GaussianMixturePrior as GaussianMixturePrior
from robayesed.envs.priors import GaussianPrior as GaussianPrior
from robayesed.inference.types import Kernel
from robayesed.inference.weights import systematic_resampling

_DESIGN_SHIFT = 0.0
_DESIGN_SCALE = 1.0


class LinearLikelihood(NamedTuple):
    """Euler-discretised pendulum whose acceleration is linear in the parameters.

    Observations are ``(q, dq)`` and the acceleration is ``[-sin(q), -dq, u] @ theta``.
    """

    obs_dim: int = 2
    param_dim: int = 3
    design_dim: int = 1
    step_size: float = 0.05
    noise_scale: float = 0.1
    jitter_scale: float = 1e-4

    def _bijector(self):
        """Affine map from normalised designs to the control input ``u``."""
        return Block(ScalarAffine(shift=_DESIGN_SHIFT, scale=_DESIGN_SCALE), ndims=1)

    def _feature(self, obs: Array, design: Array) -> Array:
        """Regression features ``[-sin(q), -dq, u]`` multiplying the parameters."""
        q, dq = obs
        u = self._bijector().forward(design)
        return jnp.hstack([jnp.array([-jnp.sin(q), -dq]), u])

    def _drift(self, theta: Array, obs: Array, design: Array) -> Array:
        """Euler increment of the state."""
        _, dq = obs
        acceleration = self._feature(obs, design) @ theta
        return self.step_size * jnp.array([dq, acceleration])

    def _noise_std(self) -> Array:
        """Per-dimension noise standard deviation, including the jitter offset."""
        base = jnp.array([0.0, self.noise_scale])
        return jnp.sqrt(self.step_size) * base + self.jitter_scale

    def _dist(self, theta: Array, obs: Array, design: Array) -> MultivariateNormalDiag:
        """Gaussian distribution of the next observation."""
        loc = obs + self._drift(theta, obs, design)
        return MultivariateNormalDiag(loc=loc, scale_diag=self._noise_std())

    def init(self, rng_key: Array) -> Array:
        """Return the initial observation.

        Args:
            rng_key: Array
                Unused random key.

        Returns:
            Array
                Zero observation, shape (2,).
        """
        return jnp.zeros(2)

    @partial(jnp.vectorize, signature="(k),(p),(o),(d)->(o)", excluded={0})
    def sample(self, rng_key: Array, theta: Array, observations: Array, design: Array) -> Array:
        """Sample the next observation, broadcasting over leading axes.

        Args:
            rng_key: Array
                Random key, broadcast against the other inputs.
            theta: Array
                Parameters, shape (..., param_dim).
            observations: Array
                Current observation, shape (..., obs_dim).
            design: Array
                Normalised design, shape (..., design_dim).

        Returns:
            Array
                Next observation, shape (..., obs_dim).
        """
        return self._dist(theta, observations, design).sample(seed=rng_key)

    @partial(jnp.vectorize, signature="(o),(p),(o),(d)->()", excluded={0})
    def log_prob(
        self,
        next_observations: Array,
        theta: Array,
        observations: Array,
        design: Array,
    ) -> Array:
        """Log density of the next observation, broadcasting over leading axes.

        Args:
            next_observations: Array
                Next observation, shape (..., obs_dim).
            theta: Array
                Parameters, shape (..., param_dim).
            observations: Array
                Current observation, shape (..., obs_dim).
            design: Array
                Normalised design, shape (..., design_dim).

        Returns:
            Array
                Log density, shape (...).
        """
        return self._dist(theta, observations, design).log_prob(next_observations)

    def statistics(self, observation: Array, design: Array) -> tuple[Array, Array, Array]:
        """Linear-Gaussian form of the transition.

        Args:
            observation: Array
                Current observation, shape (obs_dim,).
            design: Array
                Normalised design, shape (design_dim,).

        Returns:
            tuple[Array, Array, Array]
                ``(H, h, R)`` with next-observation mean ``H @ theta + h`` and noise covariance ``R``.
        """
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
    """Build the diagonal Gaussian parameter prior, validating shapes and positivity."""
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
        prior_std: PriorStdLike
            Positive prior standard deviation, shared or one per parameter.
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
        resample_fn: Callable[[Array, Array], Array]
            Resampling function for the belief particles.
        prior_std: PriorStdLike
            Positive prior standard deviation, shared or one per parameter.
        prior_mean: Array | None
            Mean of the Gaussian parameter prior. ``None`` uses the default
            ``(14.7, 0, 3)``.

    Returns:
        BAMDP
            Belief dynamics and robust info-gain reward bundled
            for training.
    """
    from robayesed.envs.factories import create_smc_bamdp

    return create_smc_bamdp(
        create_linear_ssm(prior_std=prior_std, prior_mean=prior_mean),
        kernel=kernel,
        ess_threshold=ess_threshold,
        resample_fn=resample_fn,
        num_particles=num_particles,
    )


def create_linear_kalman_bamdp(
    prior_std: PriorStdLike = _DEFAULT_PRIOR_STD,
    prior_mean: Array | None = None,
):
    """Linear BA-MDP with closed-form Kalman beliefs and rewards.

    Args:
        prior_std: PriorStdLike
            Positive prior standard deviation, shared or one per parameter.
        prior_mean: Array | None
            Mean of the Gaussian parameter prior. ``None`` uses the default
            ``(14.7, 0, 3)``.

    Returns:
        BAMDP
            Kalman belief dynamics and closed-form robust info-gain reward
            bundled for training.
    """
    from robayesed.envs.factories import create_kalman_bamdp

    return create_kalman_bamdp(
        create_linear_ssm(prior_std=prior_std, prior_mean=prior_mean),
    )
