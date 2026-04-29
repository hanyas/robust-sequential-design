"""Cross-cutting types: distributions, dynamics, beliefs, kernels.

Contains the protocols and lightweight data containers shared across the
``inference``, ``policy``, ``critic``, and ``envs`` subpackages. Layer-
specific types live in each subpackage's own ``types.py``
(``rsed.inference.types``, ``rsed.policy.types``, ``rsed.critic.types``).
"""

from __future__ import annotations

from typing import Any, Callable, NamedTuple, Protocol, Union, runtime_checkable

import chex
from flax.core import FrozenDict
from jax import Array

PRNGKey = chex.PRNGKey
Parameters = dict[str, Any] | FrozenDict[str, Any]

MDPReward = Callable[[Array, Array], Array]
BAMDPReward = Callable[[float, Array, "SMCBelief | KalmanBelief", Array, Array], Array]


@runtime_checkable
class Prior(Protocol):
    r"""Distribution over model parameters $\theta$."""

    def log_prob(self, theta: Array) -> Array: ...

    def sample(self, rng_key: PRNGKey, sample_shape: tuple[int, ...]) -> Array: ...


@runtime_checkable
class Likelihood(Protocol):
    r"""Generative observation model $p(x_{t+1} \mid x_t, \xi_t, \theta)$.

    The generic surface that SMC-based inference relies on: sampling and
    pointwise log-density, plus the shape attributes needed to allocate
    particles and trajectories.
    """

    obs_dim: int
    design_dim: int
    param_dim: int

    def init(self, rng_key: PRNGKey) -> Array: ...

    def sample(
        self,
        rng_key: PRNGKey,
        theta: Array,
        observations: Array,
        design: Array,
    ) -> Array: ...

    def log_prob(
        self,
        next_observations: Array,
        theta: Array,
        observations: Array,
        design: Array,
    ) -> Array: ...


@runtime_checkable
class GaussianLikelihood(Likelihood, Protocol):
    r"""Linear-Gaussian likelihood whose observation conditional is

    $x_{t+1} \mid x_t, \xi_t, \theta \sim \mathcal{N}(H\theta + h, R)$.

    Exposing ``statistics`` lets the conjugate (Kalman) filter do closed-form
    updates instead of SMC. Any likelihood that admits this decomposition
    satisfies this Protocol and can be consumed by ``update_kalman_belief``.
    """

    def statistics(
        self,
        observations: Array,
        design: Array,
    ) -> tuple[Array, Array, Array]: ...


@runtime_checkable
class Dynamics(Protocol):
    r"""Sample-able transition $p(x_{t+1} \mid x_t, \xi_t)$ with no exposed
    parameter.

    Produced by binding a :class:`Likelihood` to a concrete $\theta$ (see
    :class:`rsed.envs.dynamics.ParametricDynamics`). Mirrors the surface of
    ``Prior`` / ``Likelihood`` so the transition can be passed around as a
    first-class object with ``sample`` / ``log_prob``.
    """

    obs_dim: int
    design_dim: int

    def sample(
        self,
        rng_key: PRNGKey,
        observations: Array,
        design: Array,
    ) -> Array: ...

    def log_prob(
        self,
        next_observations: Array,
        observations: Array,
        design: Array,
    ) -> Array: ...


@runtime_checkable
class BeliefDynamics(Protocol):
    r"""Belief-conditioned transition for a Bayes-adaptive MDP.

    The transition conditions on the current belief over $\theta$ — the
    ``sample`` call draws a $\theta$ from the (alpha-tilted) belief and
    pushes the state forward through the underlying likelihood. The
    belief itself evolves via ``init_belief`` / ``update_belief``.

    ``alpha`` is **not** stored on the implementation; it is threaded
    through the call sites by the algorithm so the same dynamics object
    can be reused across robustness levels.

    The concrete belief type is implementation-defined: SMC particle clouds
    (:class:`SMCBelief`) for nonparametric posteriors or Gaussian moments
    (:class:`KalmanBelief`) for the conjugate linear-Gaussian case.
    """

    obs_dim: int
    design_dim: int
    param_dim: int

    def sample(
        self,
        rng_key: PRNGKey,
        alpha: float,
        belief: "SMCBelief | KalmanBelief",
        observation: Array,
        design: Array,
    ) -> Array: ...

    def log_prob(
        self,
        next_observation: Array,
        alpha: float,
        belief: "SMCBelief | KalmanBelief",
        observation: Array,
        design: Array,
    ) -> Array: ...

    def init_belief(
        self,
        rng_key: PRNGKey,
    ) -> "SMCBelief | KalmanBelief": ...

    def update_belief(
        self,
        rng_key: PRNGKey,
        alpha: float,
        belief: "SMCBelief | KalmanBelief",
        observations: Array,
        designs: Array,
        time_index: int,
    ) -> "SMCBelief | KalmanBelief": ...


class SMCBelief(NamedTuple):
    """Particle approximation of an alpha-tilted posterior belief.

    Maintained and updated sequentially as new observations arrive.

    Attributes:
        particles: Array
            Parameter particles.
        log_weights: Array
            Normalised log importance weights.
        weights: Array
            Normalised importance weights.
        ancestors: Array
            Resampling indices from the last resample step.
        log_prior: Array
            Log prior evaluated at each particle.
        cumulative_loglik: Array
            Cumulative log-likelihood per particle, used to recover
            nominal weights from alpha-tilted ones.
    """

    particles: Array
    log_weights: Array
    weights: Array
    ancestors: Array
    log_prior: Array
    cumulative_loglik: Array


class KalmanBelief(NamedTuple):
    """Gaussian approximation of a posterior belief.

    Used in the conjugate (Kalman) filter as a closed-form alternative to SMC.

    Attributes:
        mean: Array
            Posterior mean.
        cov: Array
            Posterior covariance.
    """

    mean: Array
    cov: Array


Belief = Union[SMCBelief, KalmanBelief]


@runtime_checkable
class Kernel(Protocol):
    """An MCMC move kernel that refreshes particles after resampling."""

    name: str

    def apply(
        self,
        rng_key: PRNGKey,
        alpha: float,
        prior: Prior,
        likelihood: Likelihood,
        belief: SMCBelief,
        observations: Array,
        designs: Array,
        time_index: int,
    ) -> tuple[SMCBelief, Array]: ...
