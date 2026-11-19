"""Cartpole generative model; a design is the force on the cart."""

from __future__ import annotations

from functools import partial
from typing import Callable
from typing import NamedTuple

import jax.numpy as jnp
from distrax import MultivariateNormalDiag
from jax import Array

from robayesed.envs.designs import AffineDesignMap
from robayesed.envs.designs import map_designs
from robayesed.envs.priors import LogNormalPrior as LogNormalPrior
from robayesed.inference.types import Kernel
from robayesed.inference.weights import systematic_resampling



class CartpoleLikelihood(NamedTuple):
    """Euler-discretised cartpole with Gaussian noise on the velocity updates.

    Observations are ``(s, q, ds, dq)``; parameters are pole length, pole mass, and cart mass.
    """

    obs_dim: int = 4
    param_dim: int = 3
    design_dim: int = 1
    step_size: float = 0.05
    noise_scale: float = 0.1
    jitter_scale: float = 1e-4

    def _drift(self, theta: Array, obs: Array, design: Array) -> Array:
        """Euler increment of the state."""
        s, q, ds, dq = obs
        l, mp, mc = theta
        u = design[0]

        g = 9.81
        cart_damp, cart_stiff = 1e-2, 1e-2
        pole_damp, pole_stiff = 1e-2, 1e-2

        sin_q = jnp.sin(q)
        cos_q = jnp.cos(q)

        dds = (
            u
            - (cart_damp * ds + cart_stiff * s)
            - (pole_damp * dq + pole_stiff * q) * cos_q / l
            + mp * sin_q * (l * dq**2 + g * cos_q)
        ) / (mc + mp * sin_q**2)
        ddq = (
            -u * cos_q
            - mp * l * dq**2 * cos_q * sin_q
            - (mc + mp) * g * sin_q
            - (cart_damp * ds + cart_stiff * s) * cos_q
            - (pole_damp * dq + pole_stiff * q) * cos_q**2 / l
        ) / (l * mc + l * mp * sin_q**2)

        return self.step_size * jnp.array([ds, dq, dds, ddq])

    def _noise_std(self) -> Array:
        """Per-dimension noise standard deviation, including the jitter offset."""
        base = jnp.array([0.0, 0.0, self.noise_scale, self.noise_scale])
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
                Zero observation, shape (4,).
        """
        return jnp.zeros(4)

    @partial(jnp.vectorize, signature="(k),(p),(o),(d)->(o)", excluded={0})
    def sample(self, rng_key: Array, theta: Array, obs: Array, design: Array) -> Array:
        """Sample the next observation, broadcasting over leading axes.

        Args:
            rng_key: Array
                Random key, broadcast against the other inputs.
            theta: Array
                Parameters, shape (..., param_dim).
            obs: Array
                Current observation, shape (..., obs_dim).
            design: Array
                Cart force, shape (..., design_dim).

        Returns:
            Array
                Next observation, shape (..., obs_dim).
        """
        return self._dist(theta, obs, design).sample(seed=rng_key)

    @partial(jnp.vectorize, signature="(o),(p),(o),(d)->()", excluded={0})
    def log_prob(self, next_obs: Array, theta: Array, obs: Array, design: Array) -> Array:
        """Log density of the next observation, broadcasting over leading axes.

        Args:
            next_obs: Array
                Next observation, shape (..., obs_dim).
            theta: Array
                Parameters, shape (..., param_dim).
            obs: Array
                Current observation, shape (..., obs_dim).
            design: Array
                Cart force, shape (..., design_dim).

        Returns:
            Array
                Log density, shape (...).
        """
        return self._dist(theta, obs, design).log_prob(next_obs)


_DEFAULT_LOG_PRIOR_MEAN = jnp.zeros(3)
_DEFAULT_LOG_PRIOR_COV = jnp.diag(jnp.array([0.1, 0.1, 0.1]) ** 2)


def create_cartpole_ssm(*, design_bounds: tuple[float, float] = (-5.0, 5.0)):
    """Cartpole state-space model with the default log-normal prior.

    Args:
        design_bounds: tuple[float, float]
            Cart forces of the normalised designs -1 and 1.

    Returns:
        SSM
            Likelihood of normalised designs and prior, bundled for inference-only use.
    """
    from robayesed.envs.types import SSM

    return SSM(
        likelihood=map_designs(CartpoleLikelihood(), AffineDesignMap(*design_bounds)),
        prior=LogNormalPrior(
            log_mean=_DEFAULT_LOG_PRIOR_MEAN,
            log_cov=_DEFAULT_LOG_PRIOR_COV,
        ),
    )


def create_cartpole_bamdp(
    kernel: Kernel,
    num_particles: int = 128,
    ess_threshold: float = 0.75,
    resample_fn: Callable = systematic_resampling,
):
    """Cartpole BA-MDP with an SMC belief and robust info-gain reward.

    Args:
        kernel: Kernel
            Rejuvenation move kernel for the inner SMC belief.
        num_particles: int
            Inner belief particles ``M``.
        ess_threshold: float
            ESS fraction triggering the inner resample-move step.
        resample_fn: Callable
            Resampling function for the belief particles.

    Returns:
        BAMDP
            Belief dynamics and robust info-gain reward bundled
            for training.
    """
    from robayesed.envs.factories import create_smc_bamdp

    return create_smc_bamdp(
        create_cartpole_ssm(),
        kernel=kernel,
        ess_threshold=ess_threshold,
        resample_fn=resample_fn,
        num_particles=num_particles,
    )
