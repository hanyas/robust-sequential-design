"""Distributions, dynamics, beliefs, and SMC containers / per-step diagnostics."""

from __future__ import annotations

from typing import Any
from typing import Callable
from typing import NamedTuple
from typing import Protocol
from typing import TypeAlias
from typing import TypeVar
from typing import Union
from typing import runtime_checkable

from flax.core import FrozenDict
from jax import Array

Parameters = dict[str, Any] | FrozenDict[str, Any]
BeliefT = TypeVar("BeliefT")


class MDPReward(Protocol):
    """Reward callable used by an MDP."""

    def __call__(self, observation: Array, design: Array) -> Array: ...


BAMDPReward: TypeAlias = Callable[[float, Array, BeliefT, Array, Array], Array]


@runtime_checkable
class Prior(Protocol):
    r"""Distribution over model parameters $\theta$."""

    def log_prob(self, theta: Array) -> Array: ...

    def sample(self, rng_key: Array, sample_shape: tuple[int, ...]) -> Array: ...


@runtime_checkable
class Likelihood(Protocol):
    r"""Generative observation model $p(x_{t+1} \mid x_t, \xi_t, \theta)$."""

    @property
    def obs_dim(self) -> int: ...

    @property
    def design_dim(self) -> int: ...

    @property
    def param_dim(self) -> int: ...

    def init(self, rng_key: Array) -> Array: ...

    def sample(
        self,
        rng_key: Array,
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
    r"""Linear-Gaussian likelihood whose observation conditional is"""

    def statistics(
        self,
        observation: Array,
        design: Array,
    ) -> tuple[Array, Array, Array]: ...


@runtime_checkable
class Dynamics(Protocol):
    r"""Sample-able transition $p(x_{t+1} \mid x_t, \xi_t)$."""

    @property
    def likelihood(self) -> Likelihood: ...

    @property
    def obs_dim(self) -> int: ...

    @property
    def design_dim(self) -> int: ...

    def sample(
        self,
        rng_key: Array,
        observation: Array,
        design: Array,
    ) -> Array: ...

    def log_prob(
        self,
        next_observation: Array,
        observation: Array,
        design: Array,
    ) -> Array: ...


@runtime_checkable
class BeliefDynamics(Protocol[BeliefT]):
    r"""Belief-conditioned transition for a Bayes-adaptive MDP."""

    @property
    def prior(self) -> Prior: ...

    @property
    def likelihood(self) -> Likelihood: ...

    @property
    def obs_dim(self) -> int: ...

    @property
    def design_dim(self) -> int: ...

    @property
    def param_dim(self) -> int: ...

    def sample(
        self,
        rng_key: Array,
        alpha: float,
        belief: BeliefT,
        observation: Array,
        design: Array,
    ) -> Array: ...

    def log_prob(
        self,
        next_observation: Array,
        alpha: float,
        belief: BeliefT,
        observation: Array,
        design: Array,
    ) -> Array: ...

    def init_belief(
        self,
        rng_key: Array,
    ) -> BeliefT: ...

    def update_belief(
        self,
        rng_key: Array,
        alpha: float,
        belief: BeliefT,
        observations: Array,
        designs: Array,
        time_index: int,
    ) -> tuple[BeliefT, "BeliefInfo"]: ...


@runtime_checkable
class Tokenizer(Protocol):
    """Turns tokenizer-specific raw inputs into weighted element tokens."""

    @property
    def raw_dim(self) -> int: ...

    @property
    def num_weights(self) -> int: ...

    def __call__(self, *args: Any, **kwargs: Any) -> tuple[Array, Array]: ...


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
    """Collection of trajectory particles for SMC-based MDP control.

    Attributes:
        carry: list[Array] | None
            Recurrent policy carry state for each particle (one entry per
            GRU cell, leading particle axis), or ``None`` for stateless
            pooling and belief-set policies.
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


class BeliefMoments(NamedTuple):
    """Weighted posterior statistics computed from SMC particles.

    Attributes:
        mean: Array
            Weighted posterior mean.
        var: Array
            Weighted posterior variance.
        quantiles: Array
            Weighted posterior quantiles.
    """

    mean: Array
    var: Array
    quantiles: Array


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
