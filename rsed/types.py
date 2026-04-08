from __future__ import annotations

from typing import Any, Callable, NamedTuple, Protocol, runtime_checkable

import chex
import jax
import jax.numpy as jnp
from flax.core import FrozenDict
from jax import Array

Carry = tuple[Array, ...]

PRNGKey = chex.PRNGKey
Parameters = dict[str, Any] | FrozenDict[str, Any]


class SMCBelief(NamedTuple):
    particles: Array
    log_weights: Array
    weights: Array
    resampling_indices: Array
    log_prior: Array
    cumulative_loglik: Array


class GaussianBelief(NamedTuple):
    mean: Array
    cov: Array


class HistoryParticles(NamedTuple):
    designs: Array
    observations: Array


class HistoryState(NamedTuple):
    particles: HistoryParticles
    log_weights: Array
    weights: Array
    resampling_indices: Array
    rewards: Array


class HistoryInfo(NamedTuple):
    ess: Array
    resampled: Array


class BeliefMoments(NamedTuple):
    """Weighted posterior statistics computed from particles."""
    mean: Array
    var: Array
    quantiles: Array  # shape (..., num_quantiles)


class BeliefInfo(NamedTuple):
    """Per-step diagnostics produced during an SMC update."""
    ess: Array
    resampled: Array
    move_acceptance: Array


@runtime_checkable
class Prior(Protocol):
    def log_prob(self, theta: Array) -> Array: ...
    def sample(self, rng_key: PRNGKey, sample_shape: tuple[int, ...]) -> Array: ...


class GenericPrior(NamedTuple):
    sample: Callable[[PRNGKey, tuple[int, ...]], Array]
    log_prob: Callable[[Array], Array]


class GaussianPrior(NamedTuple):
    mean: Array
    cov: Array

    def log_prob(self, theta: Array) -> Array:
        d = self.mean.shape[0]
        diff = theta - self.mean
        return -0.5 * (
            diff @ jnp.linalg.solve(self.cov, diff)
            + jnp.linalg.slogdet(self.cov)[1]
            + d * jnp.log(2.0 * jnp.pi)
        )

    def sample(self, rng_key: PRNGKey, sample_shape: tuple[int, ...]) -> Array:
        shape = sample_shape + self.mean.shape
        eps = jax.random.normal(rng_key, shape)
        chol = jnp.linalg.cholesky(self.cov)
        return self.mean + eps @ chol.T

    def to_belief(self) -> GaussianBelief:
        return GaussianBelief(mean=self.mean, cov=self.cov)


@runtime_checkable
class Likelihood(Protocol):
    obs_dim: int
    theta_dim: int
    design_dim: int
    init_obs: Array

    def log_prob(
        self, next_observation: Array, theta: Array, observation: Array, design: Array
    ) -> Array: ...

    def sample(
        self, rng_key: PRNGKey, theta: Array, observation: Array, design: Array
    ) -> Array: ...


@runtime_checkable
class ConjugateLikelihood(Likelihood, Protocol):
    def statistics(
        self, observation: Array, design: Array
    ) -> tuple[Array, Array, Array]: ...


class GenericLikelihood(NamedTuple):
    obs_dim: int
    theta_dim: int
    design_dim: int
    init_obs: Array
    sample: Callable
    log_prob: Callable


class TractableLikelihood(NamedTuple):
    """Likelihood with a closed-form statistics() for Kalman-style updates."""
    obs_dim: int
    theta_dim: int
    design_dim: int
    init_obs: Array
    sample: Callable
    log_prob: Callable
    statistics: Callable  # (observation, design) -> (H, h, R)


class Experiment(NamedTuple):
    name: str
    obs_dim: int
    theta_dim: int
    design_dim: int
    horizon: int
    prior: Any
    likelihood: Any


class TractableExperiment(NamedTuple):
    name: str
    obs_dim: int
    theta_dim: int
    design_dim: int
    horizon: int
    prior: Any
    likelihood: Any


class ApplyKernel(Protocol):
    def __call__(
        self,
        rng_key: PRNGKey,
        alpha: float,
        prior: Any,
        likelihood: Any,
        belief: SMCBelief,
        observations: Array,
        designs: Array,
        time_index: int,
    ) -> tuple[SMCBelief, Array]: ...  # belief, move_acceptance


class Kernel(NamedTuple):
    name: str
    apply: ApplyKernel


class InitializeBeliefPolicy(Protocol):
    def __call__(
        self,
        rng_key: PRNGKey,
        particles: Array,
        alpha_weights: Array,
        nominal_weights: Array,
    ) -> Parameters: ...


class ResetBeliefPolicy(Protocol):
    def __call__(self, batch_size: int) -> Any: ...


class SampleBeliefPolicy(Protocol):
    def __call__(
        self,
        rng_key: PRNGKey,
        params: Parameters,
        particles: Array,
        alpha_weights: Array,
        nominal_weights: Array,
    ) -> tuple[Any, Array, Array]: ...


class LogProbBeliefPolicy(Protocol):
    def __call__(
        self,
        next_design: Array,
        params: Parameters,
        particles: Array,
        alpha_weights: Array,
        nominal_weights: Array,
    ) -> Array: ...


class SampleAndLogProbBeliefPolicy(Protocol):
    def __call__(
        self,
        rng_key: PRNGKey,
        params: Parameters,
        particles: Array,
        alpha_weights: Array,
        nominal_weights: Array,
    ) -> tuple[Any, Array, Array, Array]: ...


class MeanBeliefPolicy(Protocol):
    def __call__(
        self,
        params: Parameters,
        particles: Array,
        alpha_weights: Array,
        nominal_weights: Array,
    ) -> Array: ...


class EntropyBeliefPolicy(Protocol):
    def __call__(
        self,
        params: Parameters,
    ) -> Array: ...


class InitializeRecurrentPolicy(Protocol):
    def __call__(
        self,
        rng_key: PRNGKey,
        obs_dim: int,
        design_dim: int,
        batch_size: int,
    ) -> Parameters: ...


class ResetRecurrentPolicy(Protocol):
    def __call__(self, batch_size: int) -> Carry: ...


class SampleRecurrentPolicy(Protocol):
    def __call__(
        self,
        rng_key: PRNGKey,
        params: Parameters,
        carry: Carry,
        observation: Array,
        design: Array,
    ) -> tuple[Carry, Array, Array]: ...


class LogProbRecurrentPolicy(Protocol):
    def __call__(
        self,
        next_design: Array,
        params: Parameters,
        carry: Carry,
        observation: Array,
        design: Array,
    ) -> Array: ...


class CarryAndLogProbRecurrentPolicy(Protocol):
    def __call__(
        self,
        next_design: Array,
        params: Parameters,
        carry: Carry,
        observation: Array,
        design: Array,
    ) -> tuple[Carry, Array]: ...


class PathwiseLogProbRecurrentPolicy(Protocol):
    def __call__(
        self,
        params: Parameters,
        observations: Array,
        designs: Array,
    ) -> Array: ...


class SampleAndLogProbRecurrentPolicy(Protocol):
    def __call__(
        self,
        rng_key: PRNGKey,
        params: Parameters,
        carry: Carry,
        observation: Array,
        design: Array,
    ) -> tuple[Carry, Array, Array, Array]: ...


class MeanRecurrentPolicy(Protocol):
    def __call__(
        self,
        params: Parameters,
        carry: Carry,
        observation: Array,
        design: Array,
    ) -> Array: ...


class EntropyRecurrentPolicy(Protocol):
    def __call__(
        self,
        params: Parameters,
    ) -> Array: ...


class Policy(NamedTuple):
    kind: str
    dim: int
    init: InitializeBeliefPolicy | InitializeRecurrentPolicy
    reset: ResetBeliefPolicy | ResetRecurrentPolicy
    sample: SampleBeliefPolicy | SampleRecurrentPolicy
    log_prob: LogProbBeliefPolicy | LogProbRecurrentPolicy
    carry_and_log_prob: CarryAndLogProbRecurrentPolicy
    pathwise_log_prob: PathwiseLogProbRecurrentPolicy
    sample_and_log_prob: SampleAndLogProbBeliefPolicy | SampleAndLogProbRecurrentPolicy
    mean: MeanBeliefPolicy | MeanRecurrentPolicy
    entropy: EntropyBeliefPolicy | EntropyRecurrentPolicy
