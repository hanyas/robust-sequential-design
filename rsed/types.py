"""Abstract API: data containers and Protocols used across rsed."""

from __future__ import annotations

from typing import Any, NamedTuple, Protocol, runtime_checkable

import chex
from flax.core import FrozenDict
from jax import Array

PRNGKey = chex.PRNGKey
Parameters = dict[str, Any] | FrozenDict[str, Any]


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
    satisfies this Protocol and can be consumed by ``gaussian_belief_update``.
    """

    def statistics(
        self,
        observations: Array,
        design: Array,
    ) -> tuple[Array, Array, Array]: ...


@runtime_checkable
class Task(Protocol):
    r"""Reward/objective over (obs, design)."""

    def reward_fn(self, observations: Array, design: Array) -> Array: ...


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


class GaussianBelief(NamedTuple):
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


class Cache(NamedTuple):
    """Pre-allocated buffers for the full observation and design histories.

    Used to avoid repeated memory allocation during the SMC forward sweep.

    Attributes:
        observations: Array
            Accumulated observations, (T+1, N, obs_dim).
        designs: Array
            Accumulated designs, (T, N, design_dim).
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

    Accumulates one entry per time step. After smc_for_mdp, observations has
    length T+1 while all other fields have length T.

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


@runtime_checkable
class RecurrentPolicy(Protocol):
    r"""Recurrent design policy $\pi_\phi(\xi_t \mid x_t, \xi_{t-1}, h_{t-1})$.

    The carry ``h`` is an opaque per-policy state; callers treat it as
    transparent data and round-trip it through ``reset``, ``encode``, and
    ``sample``. Implementations expose both stepwise scoring (``log_prob``,
    ``sample_and_log_prob``) and full-trajectory scoring
    (``pathwise_log_prob``, ``pathwise_hidden``).
    """

    dim: int

    def reset(self, batch_size: int) -> Any: ...

    def encode(
        self,
        carry: Any,
        observation: Array,
        design: Array,
    ) -> tuple[Any, Array]: ...

    def pathwise_hidden(
        self,
        observations: Array,
        designs: Array,
    ) -> Array: ...

    def sample(
        self,
        rng_key: PRNGKey,
        carry: Any,
        observation: Array,
        design: Array,
    ) -> tuple[Any, Array, Array]: ...

    def log_prob(
        self,
        next_design: Array,
        carry: Any,
        observation: Array,
        design: Array,
    ) -> Array: ...

    def carry_and_log_prob(
        self,
        next_design: Array,
        carry: Any,
        observation: Array,
        design: Array,
    ) -> tuple[Any, Array]: ...

    def sample_and_log_prob(
        self,
        rng_key: PRNGKey,
        carry: Any,
        observation: Array,
        design: Array,
    ) -> tuple[Any, Array, Array, Array]: ...

    def mean(
        self,
        carry: Any,
        observation: Array,
        design: Array,
    ) -> tuple[Any, Array]: ...

    def pathwise_log_prob(
        self,
        observations: Array,
        designs: Array,
    ) -> Array: ...


@runtime_checkable
class BeliefPolicy(Protocol):
    r"""Belief-conditioned design policy $\pi_\phi(\xi_t \mid b_t, x_t)$.

    The belief $b_t$ is the particle posterior over $\theta$ after
    incorporating observations up to $x_t$. Because the BA-MDP transition
    depends on $x_t$ alongside $\theta$, the policy also conditions on the
    current observation. Stateless wrt. the policy's internal carry:
    the belief and the observation are the memory.
    """

    dim: int

    def reset(self, batch_size: int) -> Any: ...

    def sample(
        self,
        rng_key: PRNGKey,
        belief: SMCBelief,
        observation: Array,
    ) -> tuple[Any, Array, Array]: ...

    def log_prob(
        self,
        design: Array,
        belief: SMCBelief,
        observation: Array,
    ) -> Array: ...

    def sample_and_log_prob(
        self,
        rng_key: PRNGKey,
        belief: SMCBelief,
        observation: Array,
    ) -> tuple[Any, Array, Array, Array]: ...

    def mean(
        self,
        belief: SMCBelief,
        observation: Array,
    ) -> Array: ...


@runtime_checkable
class RecurrentCritic(Protocol):
    r"""Recurrent Q-critic ensemble with a shared history encoder.

    Produces per-step hidden states via ``pathwise_hidden`` and scores
    designs with an ensemble-axis head.
    """

    num_heads: int

    def pathwise_hidden(
        self,
        observations: Array,
        designs: Array,
    ) -> Array: ...

    def evaluate_ensemble(
        self,
        hidden: Array,
        design: Array,
    ) -> Array: ...

    def evaluate_ensemble_batched(
        self,
        hidden: Array,
        designs: Array,
    ) -> Array: ...
