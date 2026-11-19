"""Cartpole generative model with affine design transform."""

from __future__ import annotations

from functools import partial
from typing import Callable
from typing import NamedTuple

import jax.numpy as jnp
from distrax import Block
from distrax import MultivariateNormalDiag
from distrax import ScalarAffine
from jax import Array

from robayesed.envs.priors import LogNormalPrior as LogNormalPrior
from robayesed.inference.types import Kernel
from robayesed.inference.weights import systematic_resampling

_DESIGN_SHIFT = 0.0
_DESIGN_SCALE = 5.0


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

    def _bijector(self):
        """Affine map from normalised designs to the cart force."""
        return Block(ScalarAffine(shift=_DESIGN_SHIFT, scale=_DESIGN_SCALE), ndims=1)

    def _drift(self, theta: Array, obs: Array, design: Array) -> Array:
        """Euler increment of the state."""
        s, q, ds, dq = obs
        l, mp, mc = theta
        u = self._bijector().forward(design)[0]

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

    ## More realistic cartpole model with correlated noise but extremly slow (unusable)

    # cart_force_noise_scale: float = 0.08
    # pole_torque_noise_scale: float = 0.005

    # def _loc_and_scale_tril(self, theta: Array, obs: Array, design: Array):
    #     s, q, ds, dq = obs
    #     l, mp, mc = theta

    #     dt = self.step_size
    #     u = self._bijector().forward(design)[0]

    #     g = 9.81

    #     cart_stiff = 1e-2
    #     cart_damp = 1e-2
    #     pole_stiff = 1e-2
    #     pole_damp = 1e-2

    #     sig_f = self.cart_force_noise_scale
    #     sig_tau = self.pole_torque_noise_scale

    #     sin_q = jnp.sin(q)
    #     cos_q = jnp.cos(q)

    #     # Convention: l is COM distance from pivot.
    #     # Physical rod length is 2*l.
    #     a = l
    #     J = (4.0 / 3.0) * mp * l**2

    #     A = mc + mp
    #     B = mp * a * cos_q

    #     det = A * J - B**2
    #     inv_det = 1.0 / det

    #     rhs_s = u - cart_stiff * s - cart_damp * ds + mp * a * sin_q * dq**2

    #     rhs_q = -mp * g * a * sin_q - pole_stiff * q - pole_damp * dq

    #     dds = inv_det * (J * rhs_s - B * rhs_q)
    #     ddq = inv_det * (A * rhs_q - B * rhs_s)

    #     loc = obs + dt * jnp.array([ds, dq, dds, ddq])

    #     # C = M^{-1} Gamma, where Gamma = diag(sig_f, sig_tau).
    #     c00 = inv_det * J * sig_f
    #     c01 = -inv_det * B * sig_tau
    #     c10 = -inv_det * B * sig_f
    #     c11 = inv_det * A * sig_tau

    #     # S = C C^T.
    #     S00 = c00**2 + c01**2
    #     S01 = c00 * c10 + c01 * c11
    #     S11 = c10**2 + c11**2

    #     # Analytic Cholesky of S.
    #     # This is exact up to the tiny regularization terms.
    #     eps = self.jitter_scale**2

    #     Ls00 = jnp.sqrt(S00 + eps)
    #     Ls10 = S01 / Ls00
    #     Ls11 = jnp.sqrt(jnp.maximum(S11 - Ls10**2, 0.0) + eps)

    #     # Cholesky of the time covariance:
    #     #
    #     # [[dt^3 / 3, dt^2 / 2],
    #     #  [dt^2 / 2, dt      ]]
    #     Lt00 = dt * jnp.sqrt(dt / 3.0)
    #     Lt10 = 0.5 * jnp.sqrt(3.0 * dt)
    #     Lt11 = 0.5 * jnp.sqrt(dt)

    #     # scale_tril = kron(L_t, L_s), with state ordering [s, q, ds, dq].
    #     scale_tril = jnp.array(
    #         [
    #             [Lt00 * Ls00, 0.0, 0.0, 0.0],
    #             [Lt00 * Ls10, Lt00 * Ls11, 0.0, 0.0],
    #             [Lt10 * Ls00, 0.0, Lt11 * Ls00, 0.0],
    #             [Lt10 * Ls10, Lt10 * Ls11, Lt11 * Ls10, Lt11 * Ls11],
    #         ]
    #     )

    #     return loc, scale_tril

    # def _dist(self, theta: Array, obs: Array, design: Array):
    #     loc, scale_tril = self._loc_and_scale_tril(theta, obs, design)
    #     return distrax.MultivariateNormalTri(
    #         loc=loc,
    #         scale_tri=scale_tril,
    #         is_lower=True,
    #     )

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
                Normalised design, shape (..., design_dim).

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
                Normalised design, shape (..., design_dim).

        Returns:
            Array
                Log density, shape (...).
        """
        return self._dist(theta, obs, design).log_prob(next_obs)


_DEFAULT_LOG_PRIOR_MEAN = jnp.zeros(3)
_DEFAULT_LOG_PRIOR_COV = jnp.diag(jnp.array([0.1, 0.1, 0.1]) ** 2)


def create_cartpole_ssm():
    """Cartpole state-space model with the default log-normal prior.

    Returns:
        SSM
            Likelihood and prior bundled for inference-only use.
    """
    from robayesed.envs.types import SSM

    return SSM(
        likelihood=CartpoleLikelihood(),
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
