"""Distributions, dynamics, beliefs, and SMC containers / per-step diagnostics."""

from __future__ import annotations

from typing import Any
from typing import NamedTuple
from typing import Protocol
from typing import TypeVar
from typing import Union
from typing import runtime_checkable

from flax.core import FrozenDict
from jax import Array

Parameters = dict[str, Any] | FrozenDict[str, Any]
BeliefT = TypeVar("BeliefT")

@runtime_checkable
class Prior(Protocol):
    """Distribution over model parameters theta."""

    def log_prob(self, theta: Array) -> Array:
        """Log density of parameters ``theta``."""
        ...

    def sample(self, rng_key: Array, sample_shape: tuple[int, ...]) -> Array:
        """Draw parameters with leading shape ``sample_shape``."""
        ...


@runtime_checkable
class Likelihood(Protocol):
    """Generative model of the next observation given the current observation, design, and parameters."""

    @property
    def obs_dim(self) -> int:
        """Observation dimension."""
        ...

    @property
    def design_dim(self) -> int:
        """Design dimension."""
        ...

    @property
    def param_dim(self) -> int:
        """Parameter dimension."""
        ...

    def init(self, rng_key: Array) -> Array:
        """Initial observation."""
        ...

    def sample(
        self,
        rng_key: Array,
        theta: Array,
        observations: Array,
        design: Array,
    ) -> Array:
        """Sample the next observation given parameters, current observation, and design."""
        ...

    def log_prob(
        self,
        next_observations: Array,
        theta: Array,
        observations: Array,
        design: Array,
    ) -> Array:
        """Log density of the next observation given parameters, current observation, and design."""
        ...


@runtime_checkable
class GaussianLikelihood(Likelihood, Protocol):
    """Likelihood whose next observation is Gaussian with mean affine in the parameters."""

    def statistics(
        self,
        observation: Array,
        design: Array,
    ) -> tuple[Array, Array, Array]:
        """Return ``(H, h, R)``: next-observation mean ``H @ theta + h`` and noise covariance ``R``."""
        ...


@runtime_checkable
class BeliefDynamics(Protocol[BeliefT]):
    """Belief-conditioned transition for a Bayes-adaptive MDP."""

    @property
    def prior(self) -> Prior:
        """Prior over the model parameters."""
        ...

    @property
    def likelihood(self) -> Likelihood:
        """Observation likelihood."""
        ...

    @property
    def obs_dim(self) -> int:
        """Observation dimension."""
        ...

    @property
    def design_dim(self) -> int:
        """Design dimension."""
        ...

    @property
    def param_dim(self) -> int:
        """Parameter dimension."""
        ...

    def sample(
        self,
        rng_key: Array,
        alpha: float,
        belief: BeliefT,
        observation: Array,
        design: Array,
    ) -> Array:
        """Sample the next observation from the belief's posterior predictive."""
        ...

    def log_prob(
        self,
        next_observation: Array,
        alpha: float,
        belief: BeliefT,
        observation: Array,
        design: Array,
    ) -> Array:
        """Log density of the next observation under the belief's posterior predictive."""
        ...

    def reward(
        self,
        alpha: float,
        next_observation: Array,
        belief: BeliefT,
        observation: Array,
        design: Array,
    ) -> Array:
        """Robust one-step information gain of the transition under the dynamics' objective."""
        ...

    def init_belief(
        self,
        rng_key: Array,
        alpha: float = 1.0,
    ) -> BeliefT:
        """Build the initial belief for robustness parameter ``alpha``."""
        ...

    def update_belief(
        self,
        rng_key: Array,
        alpha: float,
        belief: BeliefT,
        observations: Array,
        designs: Array,
        time_index: int,
    ) -> tuple[BeliefT, "BeliefInfo"]:
        """Condition the belief on the transition into ``observations[time_index]`` and return diagnostics."""
        ...


@runtime_checkable
class Tokenizer(Protocol):
    """Turns tokenizer-specific raw inputs into weighted element tokens."""

    @property
    def raw_dim(self) -> int:
        """Width of each token."""
        ...

    @property
    def num_weights(self) -> int:
        """Number of log-weight channels per token."""
        ...

    def __call__(self, *args: Any, **kwargs: Any) -> tuple[Array, Array]:
        """Return the tokens and their log-weights."""
        ...


class SMCBelief(NamedTuple):
    """Particle approximation of an alpha-tilted posterior belief.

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

    Attributes:
        mean: Array
            Posterior mean.
        cov: Array
            Posterior covariance.
    """

    mean: Array
    cov: Array


Belief = Union[SMCBelief, KalmanBelief]


class Cache(NamedTuple):
    """Pre-allocated buffers for the full observation and design histories.

    Attributes:
        observations: Array
            Accumulated observations, (N, T+1, obs_dim).
        designs: Array
            Accumulated designs, (N, T, design_dim).
    """

    observations: Array
    designs: Array


class Rollout(NamedTuple):
    """Canonical batch-major record of one batch of collected episodes.

    Attributes:
        observations: Array
            Full observation trajectories, (N, T+1, obs_dim).
        designs: Array
            Full design trajectories, (N, T, design_dim); ``designs[:, t]``
            is the design chosen at decision time ``t``.
        rewards: Array
            Per-step rewards, (N, T).
        beliefs: SMCBelief | KalmanBelief | None
            Per-step beliefs with leaves of leading shape (N, T+1);
            entry ``t`` is the belief after absorbing ``t`` transitions,
            so entry ``0`` is the prior belief. ``None`` for belief-free
            (fully observed) rollouts.
    """

    observations: Array
    designs: Array
    rewards: Array
    beliefs: Union[SMCBelief, KalmanBelief, None]


class Particles(NamedTuple):
    """Collection of trajectory particles for SMC-based BA-MDP control.

    Attributes:
        carry: list[Array] | None
            Per-particle policy state; always ``None`` for the stateless
            pooled-history policies.
        observations: Array
            Current observations.
        designs: Array
            Most recent designs.
    """

    carry: list[Array] | None
    observations: Array
    designs: Array


class History(NamedTuple):
    """Weighted particle cloud produced by the SMC forward sweep.

    Attributes:
        particles: Particles
            Particles at each time step.
        log_weights: Array
            Normalised log importance weights.
        weights: Array
            Normalised importance weights.
        ancestors: Array
            Resampling indices recorded at each step.
        rewards: Array
            Per-particle rewards at each step.
    """

    particles: Particles
    log_weights: Array
    weights: Array
    ancestors: Array
    rewards: Array


class HistoryInfo(NamedTuple):
    """Per-step diagnostics from the SMC history filter.

    Attributes:
        ess: Array
            Effective sample size at this step.
        resampled: Array
            Whether resampling was triggered at this step.
    """

    ess: Array
    resampled: Array


class BeliefInfo(NamedTuple):
    """Per-step diagnostics produced during an SMC belief update.

    Attributes:
        ess: Array
            Effective sample size after reweighting.
        resampled: Array
            Whether resampling was triggered at this step.
        move_acceptance: Array
            MCMC move acceptance rate; NaN if no move was made.
    """

    ess: Array
    resampled: Array
    move_acceptance: Array
