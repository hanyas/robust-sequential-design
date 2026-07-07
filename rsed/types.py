"""Cross-cutting types: distributions, dynamics, beliefs, and SMC
bookkeeping containers / per-step diagnostics. The move-kernel protocols
live in ``rsed.inference.types``.
"""

from __future__ import annotations

from typing import Any, Callable, NamedTuple, Protocol, Union, runtime_checkable

from flax.core import FrozenDict
from jax import Array

Parameters = dict[str, Any] | FrozenDict[str, Any]

MDPReward = Callable[[Array, Array], Array]
BAMDPReward = Callable[[float, Array, "SMCBelief | KalmanBelief", Array, Array], Array]


@runtime_checkable
class Prior(Protocol):
    r"""Distribution over model parameters $\theta$."""

    def log_prob(self, theta: Array) -> Array: ...

    def sample(self, rng_key: Array, sample_shape: tuple[int, ...]) -> Array: ...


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
        rng_key: Array,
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
    ``sample`` call draws a $\theta$ from the *nominal* posterior
    (recovered from the alpha-tilted belief by deterministic
    reweighting, matching the objective's nominal path measure) and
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
        rng_key: Array,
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
        rng_key: Array,
    ) -> "SMCBelief | KalmanBelief": ...

    def update_belief(
        self,
        rng_key: Array,
        alpha: float,
        belief: "SMCBelief | KalmanBelief",
        observations: Array,
        designs: Array,
        time_index: int,
    ) -> tuple["SMCBelief | KalmanBelief", "BeliefInfo"]: ...


@runtime_checkable
class Tokenizer(Protocol):
    """Turns raw inputs into a weighted set of per-element tokens.

    A tokenizer owns everything that distinguishes one input modality from
    another: how each element is featurised (a ``(design, observation)``
    pair, a transition triple, a standardised particle) plus its per-element
    ``log_weights`` — a validity mask in ``{0, -inf}`` for padded history, or
    ``log`` importance weights for a particle cloud. Every reducer (pooling,
    set-attention, moments) consumes the same ``(tokens, log_weights)`` pair,
    so a tokenizer plugs into any of them. ``raw_dim`` is the per-token width.
    """

    @property
    def raw_dim(self) -> int: ...

    def __call__(self, *raw: Array) -> tuple[Array, Array]: ...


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


class Cache(NamedTuple):
    """Pre-allocated buffers for the full observation and design histories.

    Used to avoid repeated memory allocation during the SMC forward sweep.
    Layout is particle-major so per-particle history slices are contiguous;
    this matches what both the belief update and history-set policy consume.

    Attributes:
        observations: Array
            Accumulated observations, (N, T+1, obs_dim).
        designs: Array
            Accumulated designs, (N, T, design_dim).
    """

    observations: Array
    designs: Array


class Particles(NamedTuple):
    """Collection of trajectory particles for SMC-based MDP control.

    Each particle carries the recurrent policy state, the current observation,
    and the most recent design.

    Attributes:
        carry: list[Array]
            Recurrent policy carry state for each particle (one entry per
            GRU cell, leading particle axis).
        observations: Array
            Current observations.
        designs: Array
            Most recent designs.
    """

    carry: list[Array]
    observations: Array
    designs: Array


class History(NamedTuple):
    """Weighted particle cloud produced by the SMC forward sweep.

    Accumulates one entry per time step. After ``smc_for_mdp`` /
    ``smc_for_bamdp`` every field has leading length T+1; index 0 holds
    the initial entry prepended by the sweep.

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
